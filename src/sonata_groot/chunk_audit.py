"""Per-chunk audit of a finished evaluation: the view aggregates hide.

Written 2026-09-12 after an aggregate validation MAE of 0.797 mm concealed three
things that only appeared per-chunk:

  * the policy FAILED on one held-out episode of four (clp-3, 3.068 mm, worse
    than predicting no motion), while validation showed 0.795 mm;
  * 4.6% of chunks commanded >5 mm of travel while the probe moved <1 mm, and
    on the failing episode those 16% of chunks produced 52% of its error;
  * every such blow-up was along z, the probe's contact axis.

None of that is visible in `trans_mae_mm`. `error_analysis.py` could have shown
part of it, but the rig pipeline ran `run_eval.py --no-arrays --no-per-episode`,
so the arrays it needs were never written. Run evaluations WITH arrays -- they
cost ~3.7 MB per checkpoint against 88 kB without, which is not a saving worth
being unable to diagnose a model.

Everything here reads only the per-episode `arrays.npz` a run already wrote.
No GPU, no dataset, no GR00T-H.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np

M_TO_MM = 1000.0

#: A "blow-up": the policy commands a large motion while the probe barely moves.
#: Defaults chosen from the measured rig distribution -- real |z| exceeds 5 mm in
#: 3.5% of chunks, and 5 mm is ~4x the largest in-plane motion ever recorded.
BLOWUP_PRED_MM = 5.0
BLOWUP_ACTUAL_MM = 1.0


def _pred_key(d) -> str:
    """The model's prediction key, as distinct from the baselines'."""
    base = {"pred_zero_delta", "pred_copy_last", "pred_constant_velocity",
            "pred_oracle"}
    keys = [k for k in d.files if k.startswith("pred_") and k not in base]
    assert len(keys) == 1, (
        f"expected exactly one model prediction key, found {keys}. "
        f"Pass method= explicitly."
    )
    return keys[0]


def iter_episodes(run_dir: str | Path, split: str) -> Iterator[tuple[int, Any]]:
    """Yield (episode_index, loaded npz) for each episode of a split."""
    root = Path(run_dir)
    hits = sorted(root.glob(f"*/{split}/episodes/episode_*/arrays.npz"))
    if not hits:
        hits = sorted(root.glob(f"{split}/episodes/episode_*/arrays.npz"))
    assert hits, (
        f"no per-episode arrays under {root}/*/{split}/. The evaluation was "
        f"probably run with --no-arrays or --no-per-episode; rerun without them."
    )
    for f in hits:
        yield int(f.parent.name.split("_")[1]), np.load(f)


def axis_profile(run_dir: str | Path, split: str) -> dict[str, dict[str, Any]]:
    """ACTUAL probe displacement over the horizon, by phase and axis (mm).

    This is what says whether the axes are comparable at all. On our rig they
    are not: x never exceeded 1.53 mm and y 3.20 mm, while z reached 84.58 mm,
    because z is the contact axis and carries lift-offs.
    """
    acc: dict[str, list[np.ndarray]] = {}
    for _, d in iter_episodes(run_dir, split):
        end = d["target"][:, -1, :3] * M_TO_MM
        for ph in np.unique(d["phase"]):
            acc.setdefault(str(ph), []).append(np.abs(end[d["phase"] == ph]))
    out = {}
    for ph, chunks in acc.items():
        a = np.concatenate(chunks)
        out[ph] = {"n": int(len(a))}
        for j, ax in enumerate("xyz"):
            out[ph][ax] = {
                "median": float(np.median(a[:, j])),
                "p95": float(np.percentile(a[:, j], 95)),
                "max": float(a[:, j].max()),
            }
    return out


def blowups(run_dir: str | Path, split: str, *,
            pred_mm: float = BLOWUP_PRED_MM,
            actual_mm: float = BLOWUP_ACTUAL_MM) -> dict[str, Any]:
    """Chunks where the policy commands large motion and the probe barely moves.

    Reported per episode AND with the share of total error they carry, because
    a small number of them can dominate an episode's MAE: on clp-3, 16.3% of
    chunks produced 51.9% of the error.

    `dominant_axis` matters for deployment. A failure confined to one axis is a
    different engineering problem -- and on the contact axis, a safety one.
    """
    per_ep, tot, n_tot = {}, 0, 0
    for ep, d in iter_episodes(run_dir, split):
        P = d[_pred_key(d)][:, :, :3] * M_TO_MM
        T = d["target"][:, :, :3] * M_TO_MM
        pm = np.linalg.norm(P[:, -1], axis=1)
        am = np.linalg.norm(T[:, -1], axis=1)
        err = np.linalg.norm(P - T, axis=2).mean(1)
        mask = (pm > pred_mm) & (am < actual_mm)
        axis_share = (np.abs(P[mask, -1]).sum(0) / max(np.abs(P[mask, -1]).sum(), 1e-9)
                      if mask.any() else np.zeros(3))
        per_ep[ep] = {
            "n_chunks": int(len(pm)),
            "n_blowups": int(mask.sum()),
            "rate": float(mask.mean()),
            "share_of_error": float(err[mask].sum() / err.sum()) if err.sum() else 0.0,
            "mae_mm": float(err.mean()),
            "mae_excluding_blowups_mm": float(err[~mask].mean()) if (~mask).any() else 0.0,
            "dominant_axis": "xyz"[int(np.argmax(axis_share))] if mask.any() else None,
            "axis_share": [float(v) for v in axis_share],
            "frames": [int(x) for x in d["t"][mask]],
        }
        tot += int(mask.sum()); n_tot += int(len(pm))
    return {"per_episode": per_ep, "n_blowups": tot, "n_chunks": n_tot,
            "rate": (tot / n_tot) if n_tot else 0.0,
            "pred_mm": pred_mm, "actual_mm": actual_mm}


def seed_stability(run_a: str | Path, run_b: str | Path, split: str,
                   **kw) -> dict[str, Any]:
    """Do the same chunks blow up under a different sampler seed?

    This separates two diagnoses with different remedies. Recurring failures are
    driven by the observation, and sample averaging or temporal ensembling will
    NOT remove them. Non-recurring ones are diffusion sampling variance, and
    will. On our rig 84% recurred -- the dominant population was deterministic.
    """
    A = {ep: d for ep, d in iter_episodes(run_a, split)}
    B = {ep: d for ep, d in iter_episodes(run_b, split)}
    assert set(A) == set(B), f"different episodes: {sorted(set(A) ^ set(B))}"
    out, rec, tot = {}, 0, 0
    for ep in sorted(A):
        da, db = A[ep], B[ep]
        assert (da["t"] == db["t"]).all(), f"episode {ep}: different chunks"
        T = da["target"][:, -1, :3] * M_TO_MM
        pa = da[_pred_key(da)][:, -1, :3] * M_TO_MM
        pb = db[_pred_key(db)][:, -1, :3] * M_TO_MM
        am = np.linalg.norm(T, axis=1)
        ma = (np.linalg.norm(pa, axis=1) > kw.get("pred_mm", BLOWUP_PRED_MM)) & (am < kw.get("actual_mm", BLOWUP_ACTUAL_MM))
        mb = (np.linalg.norm(pb, axis=1) > kw.get("pred_mm", BLOWUP_PRED_MM)) & (am < kw.get("actual_mm", BLOWUP_ACTUAL_MM))
        out[ep] = {
            "a": int(ma.sum()), "b": int(mb.sum()), "both": int((ma & mb).sum()),
            "max_pred_diff_mm": float(np.abs(np.linalg.norm(pa, axis=1)
                                             - np.linalg.norm(pb, axis=1)).max()),
        }
        rec += int((ma & mb).sum()); tot += int(ma.sum())
    return {"per_episode": out, "n_a": tot, "n_recurring": rec,
            "recurrence": (rec / tot) if tot else 0.0}


def example_chunks(run_dir: str | Path, split: str, *,
                   per_phase: int = 2) -> list[dict[str, Any]]:
    """Representative individual chunks: best, median and worst per phase.

    Individual chunks in millimetres are what made the failure legible when
    ratios did not. Keep them in any report.
    """
    rows = []
    for ep, d in iter_episodes(run_dir, split):
        P = d[_pred_key(d)][:, :, :3] * M_TO_MM
        T = d["target"][:, :, :3] * M_TO_MM
        C = d["pred_copy_last"][:, :, :3] * M_TO_MM
        err = np.linalg.norm(P - T, axis=2).mean(1)
        for ph in np.unique(d["phase"]):
            idx = np.where(d["phase"] == ph)[0]
            if not len(idx):
                continue
            order = idx[np.argsort(err[idx])]
            picks = {"best": order[0], "worst": order[-1]}
            if per_phase > 2 and len(order) > 2:
                picks["median"] = order[len(order) // 2]
            for label, i in picks.items():
                i = int(i)
                rows.append({
                    "episode": ep, "t": int(d["t"][i]), "phase": str(ph),
                    "label": label,
                    "actual_mm": [round(float(v), 3) for v in T[i, -1]],
                    "policy_mm": [round(float(v), 3) for v in P[i, -1]],
                    "copy_last_mm": [round(float(v), 3) for v in C[i, -1]],
                    "miss_mm": round(float(np.linalg.norm(P[i, -1] - T[i, -1])), 3),
                    "copy_last_miss_mm": round(float(np.linalg.norm(C[i, -1] - T[i, -1])), 3),
                    "force_n": round(float(d["force_n"][i]), 2),
                })
    return rows


def audit(run_dir: str | Path, split: str) -> dict[str, Any]:
    """Everything above, in one call."""
    return {"split": split, "run": str(run_dir),
            "axis_profile": axis_profile(run_dir, split),
            "blowups": blowups(run_dir, split),
            "examples": example_chunks(run_dir, split)}
