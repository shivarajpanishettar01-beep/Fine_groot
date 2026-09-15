"""Experiment registry and model-selection logic.

A study is a set of controlled experiments, not a pile of run directories. This
module gives each experiment a machine-readable identity -- config, provenance,
GPU requirement, execution status, and (once run) its metrics -- and a single
documented rule for choosing the best checkpoint on the **validation** split,
never the test split.

Two kinds of entry live in `experiments/registry.json`:

- **executed** -- points at a finished run directory; metrics and provenance are
  read back from its `<split>.json` and `runconfig.json`.
- **NOT_EXECUTED** -- a planned experiment: its config override, the exact
  command to run it, whether it needs the GPU, and why. It carries no metrics
  and is never selectable until it has been run and its status updated.

This keeps the honest state of the study in one file: what has been measured,
what has not, and what each pending experiment would change. Nothing here reads
the test split for selection -- `select_best` refuses a test-only registry.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
import json
import logging
from pathlib import Path
from typing import Any, Sequence


logger = logging.getLogger(__name__)

# Horizon steps surfaced in every comparison table. Same set as error_analysis.
HORIZON_PROBES = (1, 5, 10, 20, 30, 40, 50)

# The documented model-selection criterion. Primary decides; ties broken by the
# secondaries in order. Selection is always on the validation split.
SELECTION_PRIMARY = "trans_mae_mm"
SELECTION_SECONDARY = ("endpoint_drift_mm", "rot_mae_deg")
SELECTION_SPLIT = "val"


@dataclass
class ExperimentEntry:
    """One row of the registry."""

    name: str
    kind: str                       # "baseline" | "train" | "eval" | "analysis"
    status: str                     # "executed" | "NOT_EXECUTED"
    description: str = ""
    gpu_required: bool = True
    run_dir: str | None = None      # for executed runs
    config: str | None = None       # override config path (for train experiments)
    command: str | None = None      # exact command to run it
    requires_verification: str = "" # a capability that must be confirmed on GR00T-H
    role: str = "candidate"         # "baseline" | "control" | "candidate"

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v not in (None, "")}


# --------------------------------------------------------------------------
# Reading metrics and provenance back from a finished run
# --------------------------------------------------------------------------


def read_run_metrics(run_dir: str | Path, split: str) -> dict[str, Any]:
    """Headline + per-horizon metrics for one split of a finished run.

    Reads the aggregate `<split>.json` an evaluation wrote. Returns {} when that
    split was not evaluated, so a registry with a missing val split degrades to
    "cannot select" rather than crashing.
    """
    # run_eval.py writes <out>/<model_name>/<split>.json -- one level deeper
    # than the flat layout this used to assume. Reading only the flat path made
    # every nested evaluation look unevaluated: the manifest shipped with an
    # empty `eval_metrics`, and `select_best` reported "no executed candidate
    # has a val-split evaluation" when the evaluations existed all along.
    # Silent, because a missing split is a legitimate state that returns {}.
    path = Path(run_dir) / f"{split}.json"
    if not path.exists():
        nested = sorted(Path(run_dir).glob(f"*/{split}.json"))
        if not nested:
            return {}
        assert len(nested) == 1, (
            f"{run_dir} holds {len(nested)} nested {split}.json files "
            f"({[str(n.parent.name) for n in nested]}). Which model this run "
            f"refers to is ambiguous; evaluate one model per output directory."
        )
        path = nested[0]
    data = json.loads(path.read_text())
    methods = data.get("methods", {})
    # The learned method is whichever is not a known baseline; fall back to the
    # last method in the table (the model is appended after the baselines).
    baseline_names = {"zero_delta", "copy_last", "constant_velocity", "oracle"}
    model_names = [m for m in methods if m not in baseline_names]
    if not model_names:
        return {}
    name = model_names[-1]
    overall = methods[name]["overall"]
    per_step = methods[name].get("per_step", {})
    step = list(per_step.get("step", []))
    trans = list(per_step.get("trans_mae_mm", []))
    probes = {}
    for p in HORIZON_PROBES:
        if p in step:
            probes[f"t+{p}"] = float(trans[step.index(p)])
    return {
        "method": name,
        "n_chunks": int(data.get("n_samples", overall.get("n", 0))),
        "n_episodes": int(data.get("n_episodes", 0)),
        "trans_mae_mm": float(overall["trans_mae_mm"]),
        "trans_rmse_mm": float(overall["trans_rmse_mm"]),
        "rot_mae_deg": float(overall["rot_mae_deg"]),
        "endpoint_drift_mm": float(overall["endpoint_drift_mm"]),
        "sign_agreement": float(overall["sign_agreement"]),
        "horizon_probes": probes,
    }


def read_run_provenance(run_dir: str | Path) -> dict[str, Any]:
    """Git/gr00t commit, base model, horizon, streams, dataset identity.

    From `runconfig.json`, plus the per-split `manifest.json` model hash when
    present. This is what ties a number to an immutable set of bytes; a registry
    entry without it is just a filename.
    """
    run_dir = Path(run_dir)
    path = run_dir / "runconfig.json"
    if not path.exists():
        return {}
    rc = json.loads(path.read_text())
    prov = {
        "sonata_groot_commit": rc.get("sonata_groot_commit"),
        "gr00t_h_commit": rc.get("gr00t_h_commit"),
        "base_model": rc.get("base_model"),
        "horizon": rc.get("horizon"),
        "streams": rc.get("streams"),
        "state_dropout_prob": rc.get("state_dropout_prob"),
        "recipe_deviations": rc.get("recipe_deviations"),
        "dataset_revision": (rc.get("dataset_revision") or {}).get("splits"),
    }
    # Model weight hash, if a per-split manifest recorded one.
    for split_dir in sorted(run_dir.glob("*/manifest.json")):
        man = json.loads(split_dir.read_text())
        mp = man.get("model_provenance") or {}
        if mp.get("model_sha256") or mp.get("weights_sha256"):
            prov["model_sha256"] = mp.get("model_sha256") or mp.get("weights_sha256")
            break
    return {k: v for k, v in prov.items() if v is not None}


# --------------------------------------------------------------------------
# Registry I/O
# --------------------------------------------------------------------------


def load_registry(path: str | Path) -> list[ExperimentEntry]:
    path = Path(path)
    if not path.exists():
        return []
    raw = json.loads(path.read_text())
    entries = raw["experiments"] if isinstance(raw, dict) else raw
    return [ExperimentEntry(**e) for e in entries]


def save_registry(entries: Sequence[ExperimentEntry], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(
        {"experiments": [e.to_dict() for e in entries]}, indent=2
    ))
    return path


def collect(entry: ExperimentEntry, *, splits: Sequence[str] = ("val", "test")) -> dict[str, Any]:
    """Full record for one experiment: identity + provenance + per-split metrics.

    NOT_EXECUTED entries come back with their plan and empty metrics; executed
    entries with everything read back from disk.
    """
    rec: dict[str, Any] = {**entry.to_dict(), "metrics": {}}
    if entry.status != "executed" or not entry.run_dir:
        return rec
    rec["provenance"] = read_run_provenance(entry.run_dir)
    for split in splits:
        m = read_run_metrics(entry.run_dir, split)
        if m:
            rec["metrics"][split] = m
    return rec


# --------------------------------------------------------------------------
# Model selection -- validation only
# --------------------------------------------------------------------------


def select_best(
    entries: Sequence[ExperimentEntry],
    *,
    split: str = SELECTION_SPLIT,
    primary: str = SELECTION_PRIMARY,
    secondary: Sequence[str] = SELECTION_SECONDARY,
) -> dict[str, Any]:
    """Choose the best executed candidate on the validation split.

    The rule, documented and fixed in advance: minimise `primary`
    (translation MAE) on the `val` split; break ties by `secondary` in order.
    Baselines and controls are excluded from selection. The test split is never
    consulted here -- selecting on test is exactly the overfitting this guards
    against, so a registry that only has test metrics returns a refusal.
    """
    candidates = []
    saw_test_only = False
    for e in entries:
        if e.status != "executed" or e.role == "baseline":
            continue
        m = read_run_metrics(e.run_dir, split) if e.run_dir else {}
        if not m:
            if e.run_dir and read_run_metrics(e.run_dir, "test"):
                saw_test_only = True
            continue
        candidates.append((e, m))

    if not candidates:
        return {
            "selected": None,
            "reason": (
                f"no executed candidate has a {split!r}-split evaluation. "
                + ("Runs were evaluated on test only; produce a val-split eval "
                   "before selecting, or selection would use the test set."
                   if saw_test_only else
                   "Run candidates and evaluate them on the validation split.")
            ),
            "split": split, "primary": primary,
        }

    def key(pair):
        _, m = pair
        return tuple([m[primary]] + [m.get(s, float("inf")) for s in secondary])

    candidates.sort(key=key)
    best, best_m = candidates[0]
    return {
        "selected": best.name,
        "run_dir": best.run_dir,
        "split": split,
        "primary": primary,
        f"{primary}": best_m[primary],
        "ranking": [
            {"name": e.name, primary: m[primary],
             **{s: m.get(s) for s in secondary}}
            for e, m in candidates
        ],
    }
