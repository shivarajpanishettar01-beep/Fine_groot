"""The frozen configuration artifact that sits beside every checkpoint and
every results file.

Many runs with small variations are coming: horizon 8 vs 16, rot6d vs Euler,
with and without the ultrasound stream, TUM_SONATA_FRANKA vs NEW_EMBODIMENT.
A results table without provenance cannot be attributed to any of them, and
three months from now nobody will remember which `runs/` directory was which.

So: one JSON, written before training starts and again beside the evaluation
output, recording every input that could move a number -- config values, git
commits of this repo and of GR00T-H, the dataset revision, and the library
versions actually imported.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field, asdict
import datetime as _dt
import json
import logging
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1


@dataclass
class RunConfig:
    """Everything needed to say what produced a number."""

    run_name: str
    created_at: str
    schema_version: int = SCHEMA_VERSION

    # Configuration, verbatim.
    dataset: dict[str, Any] = field(default_factory=dict)
    embodiment: dict[str, Any] = field(default_factory=dict)
    train: dict[str, Any] = field(default_factory=dict)
    eval: dict[str, Any] = field(default_factory=dict)

    # The fields most likely to differ between runs, promoted so they are
    # visible without reading the nested blocks.
    streams: list[str] = field(default_factory=list)
    horizon: int = 0
    chunk_end_policy: str = ""
    state_dropout_prob: float = float("nan")
    embodiment_tag: str = ""
    base_model: str = ""

    # Where this run departs from the published Open-H recipe (Table S2).
    # Empty means it follows it exactly.
    recipe_deviations: dict[str, Any] = field(default_factory=dict)

    # Provenance.
    model: dict[str, Any] = field(default_factory=dict)  # resolved checkpoint + sha256
    sonata_groot_commit: str | None = None
    gr00t_h_commit: str | None = None
    dataset_revision: dict[str, Any] = field(default_factory=dict)
    # sha256 over each split's sorted episode indices. Two runs that claim the
    # same split and disagree here did not see the same data, whatever their
    # configs say.
    split_hashes: dict[str, Any] = field(default_factory=dict)
    environment: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, default=str) + "\n")
        logger.info("wrote run config: %s", path)
        return path

    @classmethod
    def load(cls, path: str | Path) -> "RunConfig":
        data = json.loads(Path(path).read_text())
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in known})

    def assert_consistent(self) -> None:
        """Cross-check the config files against each other.

        The horizon appears in both dataset.yaml (how ground-truth chunks are
        cut) and embodiment.yaml (how many steps the model predicts). If they
        disagree, every comparison is between differently-shaped things and the
        shape assertion in evaluate.py will fire hundreds of samples in. Fail
        here instead.
        """
        ds_h = self.dataset.get("horizon")
        em_h = self.embodiment.get("action_horizon")
        assert ds_h == em_h, (
            f"horizon mismatch: configs/dataset.yaml has {ds_h}, "
            f"configs/embodiment.yaml has {em_h}. Ground-truth chunks and "
            f"model predictions would be different lengths."
        )

        ds_streams = list(self.dataset.get("streams", []))
        em_streams = list(self.embodiment.get("streams", []))
        assert ds_streams == em_streams, (
            f"stream mismatch (order matters -- it is the order the model "
            f"receives views in): dataset.yaml {ds_streams} vs "
            f"embodiment.yaml {em_streams}"
        )

        if self.train:
            assert not self.train.get("tune_llm", False) or self.recipe_deviations, (
                "tune_llm is on but no deviation was recorded -- capture() must "
                "run before assert_consistent()"
            )
            splits = self.train.get("include_splits") or []
            assert "test" not in splits, (
                "configs/train.yaml includes the test split. Every evaluation "
                "number from this run would be meaningless."
            )
            assert "val" not in splits, (
                "configs/train.yaml includes the val split, which is held back "
                "for model selection."
            )

    def _fps(self) -> float:
        """The dataset's frame rate from info.json; 30 (TUM SonATA) when unknown."""
        return float((self.dataset_revision or {}).get("fps") or 30.0)

    def summary(self) -> str:
        return (
            f"{self.run_name}\n"
            f"  embodiment  {self.embodiment_tag}  from {self.base_model}\n"
            f"  streams     {', '.join(self.streams)}\n"
            f"  targets     horizon {self.horizon} "
            f"({self.horizon / self._fps():.2f} s at {self._fps():g} Hz), relative EEF + rot6d, "
            f"chunk-end={self.chunk_end_policy}\n"
            f"  state       dropout {self.state_dropout_prob} "
            f"({'vision-only' if self.state_dropout_prob >= 1.0 else 'state visible'})\n"
            f"  commits     sonata-groot {_short(self.sonata_groot_commit)}  "
            f"gr00t-h {_short(self.gr00t_h_commit)}\n"
            f"  dataset     {self.dataset_revision.get('subset_root', '?')} "
            f"({self.dataset_revision.get('total_episodes', '?')} episodes)\n"
            f"  recipe      {self._recipe_line()}"
        )

    def _recipe_line(self) -> str:
        if not self.train:
            return "n/a (no training config)"
        if not self.recipe_deviations:
            return "follows Open-H Table S2 exactly"
        keys = ", ".join(sorted(self.recipe_deviations))
        return f"{len(self.recipe_deviations)} deviation(s) from Table S2: {keys}"


def _short(commit: str | None) -> str:
    return commit[:10] if commit else "unknown"


# --------------------------------------------------------------------------
# Capture
# --------------------------------------------------------------------------


def git_commit(path: str | Path) -> str | None:
    """HEAD of the repository containing `path`, with a -dirty suffix.

    None when `path` is not in a git repository -- which is itself worth
    recording, because it means the code that produced a result cannot be
    recovered.
    """
    path = Path(path)
    directory = path if path.is_dir() else path.parent
    try:
        head = subprocess.run(
            ["git", "-C", str(directory), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True, timeout=20,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(directory), "status", "--porcelain"],
            capture_output=True, text=True, check=True, timeout=20,
        ).stdout.strip()
        return f"{head}-dirty" if dirty else head
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, FileNotFoundError):
        return None


def ensure_committed(
    path: str | Path,
    *,
    message: str | None = None,
    allow_dirty: bool = False,
) -> str | None:
    """Commit the working tree if it is dirty, so the run gets a clean SHA.

    A `-dirty` stamp names no recoverable state: the code that produced a
    result is whatever happened to be in the tree at the time, and it is gone
    the moment anyone edits a file. This project has already shipped a headline
    number reproducible only by retraining. So the launch path commits rather
    than records the dirt.

    Returns the resulting HEAD (never with a `-dirty` suffix), or None when
    `path` is not in a git repository -- which is itself recorded, because a run
    outside version control cannot be reproduced at all.

    `allow_dirty` restores the old behaviour for someone who genuinely wants it;
    it returns the `-dirty` SHA and logs loudly rather than committing.
    """
    path = Path(path)
    directory = path if path.is_dir() else path.parent

    def _git(*args: str, check: bool = True) -> str:
        return subprocess.run(
            ["git", "-C", str(directory), *args],
            capture_output=True, text=True, check=check, timeout=60,
        ).stdout.strip()

    try:
        _git("rev-parse", "--git-dir")
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, FileNotFoundError):
        logger.warning(
            "%s is not in a git repository: this run cannot be reproduced from "
            "source and `sonata_groot_commit` will be null", directory,
        )
        return None

    try:
        if not _git("status", "--porcelain"):
            return _git("rev-parse", "HEAD")
        if allow_dirty:
            logger.warning(
                "working tree is dirty and allow_dirty is set -- recording a "
                "-dirty SHA that names no recoverable state"
            )
            return git_commit(path)
        stamp = _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")
        _git("add", "-A")
        _git("commit", "-m", message or f"Auto-commit at launch ({stamp})",
             "--no-verify")
        head = _git("rev-parse", "HEAD")
        logger.info("committed the working tree before launch: %s", head[:10])
        return head
    except subprocess.CalledProcessError as exc:
        logger.warning(
            "could not commit before launch (%s); falling back to a -dirty SHA",
            (exc.stderr or "").strip() or exc,
        )
        return git_commit(path)


def split_hashes(dataset: Any) -> dict[str, Any]:
    """sha256 over each split's sorted episode indices, plus the counts.

    The config says which split a run trained on; this says which episodes that
    actually resolved to. They come apart whenever a filter changes -- an
    `arm_phantom` exclusion, a `require_wrench` drop, a re-conversion that
    renumbers -- and when they do, a "same splits" comparison silently is not
    one. Cheap to compute, and the only thing that can catch it.
    """
    import hashlib

    out: dict[str, Any] = {}
    try:
        episodes = getattr(dataset, "episodes", None)
        if episodes is None:
            return {"error": "dataset exposes no `episodes`"}
        # SonataDataset.episodes is a METHOD, not a property. Calling it is the
        # difference between the real episode list and a TypeError swallowed by
        # the guard below -- which is exactly what happened the first time.
        if callable(episodes):
            episodes = episodes()
        by_split: dict[str, list[int]] = {}
        for ep in episodes:
            split = getattr(ep, "split", None) or (
                ep.get("split") if isinstance(ep, dict) else None
            )
            # EpisodeRecord names it `index`; a raw jsonl row names it
            # `episode_index`. Accept both rather than silently hashing nothing.
            index = getattr(ep, "index", None)
            if index is None:
                index = getattr(ep, "episode_index", None)
            if index is None and isinstance(ep, dict):
                index = ep.get("episode_index", ep.get("index"))
            if split is None or index is None:
                continue
            by_split.setdefault(str(split), []).append(int(index))
        for split, indices in sorted(by_split.items()):
            ordered = sorted(indices)
            digest = hashlib.sha256(
                ",".join(str(i) for i in ordered).encode()
            ).hexdigest()
            out[split] = {"n_episodes": len(ordered), "sha256": digest,
                          "first": ordered[0], "last": ordered[-1]}
    except Exception as exc:  # noqa: BLE001 -- provenance must never be fatal
        return {"error": f"{type(exc).__name__}: {exc}"}
    return out


def _sha256(path: Path, *, chunk: int = 1 << 20) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def model_provenance(model_path: str | Path | None) -> dict[str, Any]:
    """Pin exactly which weights produced a set of numbers.

    Closes the "which model made these results" gap the audit flagged: a run
    directory names a checkpoint, but a checkpoint directory can be overwritten,
    resumed, or symlinked. Recording the resolved path, the training step, and
    the sha256 of every weight shard means a results table can be tied to one
    immutable set of bytes.

    Returns an empty dict for a baselines-only run (no model), and records an
    `error` string rather than raising if the checkpoint is malformed --
    provenance capture must never be what fails an evaluation.
    """
    if model_path is None:
        return {}
    try:
        path = Path(model_path).resolve()
        assert path.exists(), f"checkpoint path does not exist: {path}"

        shards = sorted(path.glob("*.safetensors"))
        weights = {p.name: _sha256(p) for p in shards}

        global_step: int | None = None
        state = path / "trainer_state.json"
        if state.exists():
            try:
                global_step = int(json.loads(state.read_text()).get("global_step"))
            except (ValueError, TypeError, json.JSONDecodeError):
                global_step = None
        if global_step is None and path.name.startswith("checkpoint-"):
            suffix = path.name.split("-", 1)[1]
            global_step = int(suffix) if suffix.isdigit() else None

        return {
            "checkpoint_path": str(path),
            "checkpoint_name": path.name,
            "global_step": global_step,
            "n_weight_shards": len(shards),
            "safetensors_sha256": weights,
        }
    except Exception as exc:  # noqa: BLE001 -- provenance must never be fatal
        logger.warning("could not capture model provenance: %s", exc)
        return {"error": f"{type(exc).__name__}: {exc}", "checkpoint_path": str(model_path)}


def gr00t_h_commit() -> str | None:
    """HEAD of the installed GR00T-H checkout, if it is an editable install."""
    try:
        import gr00t
    except ImportError:
        return None
    return git_commit(Path(gr00t.__file__).resolve().parent)


def environment_report() -> dict[str, Any]:
    """Versions of the libraries that were actually imported.

    Deliberately does not import torch: on a machine where the model stack is
    absent this must still produce a record. Torch shows up here only if
    something else already imported it, which during training it will have.
    """
    versions: dict[str, str] = {}
    for name in ("numpy", "scipy", "pandas", "pyarrow", "torch", "transformers", "gr00t"):
        module = sys.modules.get(name)
        if module is None:
            try:
                import importlib.metadata as md

                versions[name] = md.version(name)
            except Exception:  # noqa: BLE001
                continue
        else:
            versions[name] = str(getattr(module, "__version__", "unknown"))

    report: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "versions": versions,
    }

    torch = sys.modules.get("torch")
    if torch is not None and getattr(torch, "cuda", None) is not None:
        try:
            if torch.cuda.is_available():
                report["gpu"] = {
                    "name": torch.cuda.get_device_name(0),
                    "total_memory_gb": round(
                        torch.cuda.get_device_properties(0).total_memory / 2**30, 1
                    ),
                    "count": torch.cuda.device_count(),
                }
        except Exception as exc:  # noqa: BLE001
            report["gpu_error"] = str(exc)
    return report


class _Tee:
    """A write stream that forwards to two sinks: the console and a log file.

    Installed over sys.stdout/sys.stderr so that everything a run prints -- the
    tables, the progress lines, a traceback -- also lands on disk. The audit
    found no logs survived the last run; this is why.
    """

    def __init__(self, original: Any, log) -> None:
        self._original = original
        self._log = log

    def write(self, text: str) -> int:
        self._original.write(text)
        # A logging StreamHandler installed while the tee is active keeps a
        # reference to it; late records (torch atexit, interpreter shutdown)
        # can arrive after the log file is closed. Degrade to the console then,
        # never raise on the way down.
        if not self._log.closed:
            self._log.write(text)
        return len(text)

    def flush(self) -> None:
        self._original.flush()
        if not self._log.closed:
            self._log.flush()

    def __getattr__(self, name: str) -> Any:   # isatty, fileno, encoding, ...
        return getattr(self._original, name)


@contextmanager
def tee_console(run_dir: str | Path, filename: str = "console.log"):
    """Duplicate stdout and stderr into `<run_dir>/console.log` for the block.

    Install this *before* logging.basicConfig so log records, which bind to
    sys.stderr at configuration time, are captured too. Restores the original
    streams on exit even if the body raises, so a crash still leaves its
    traceback on disk.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / filename
    handle = log_path.open("a", buffering=1)   # line-buffered
    handle.write(
        f"\n===== {_dt.datetime.now(_dt.timezone.utc).isoformat(timespec='seconds')} "
        f"{' '.join(sys.argv)} =====\n"
    )
    saved_out, saved_err = sys.stdout, sys.stderr
    sys.stdout = _Tee(saved_out, handle)
    sys.stderr = _Tee(saved_err, handle)
    try:
        yield log_path
    finally:
        sys.stdout, sys.stderr = saved_out, saved_err
        handle.flush()
        handle.close()


def snapshot_environment(run_dir: str | Path, filename: str = "env_snapshot.txt") -> Path:
    """Freeze the machine state a run actually ran on, as one text file.

    `pip freeze`, `nvidia-smi`, and the flash-attn build variant -- the three
    things that silently move a number between machines and were not recorded
    last time. Every probe is best-effort: a missing tool writes a note, never
    an exception, because a provenance snapshot must not be able to fail a run.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    out = run_dir / filename

    sections: list[str] = [
        f"# captured {_dt.datetime.now(_dt.timezone.utc).isoformat(timespec='seconds')}",
        f"# python {sys.version.split()[0]}  ({sys.executable})",
        f"# platform {platform.platform()}",
    ]

    def _run(label: str, cmd: list[str]) -> None:
        try:
            result = subprocess.run(
                cmd, capture_output=True, text=True, timeout=60
            )
            body = (result.stdout or "").strip() or (result.stderr or "").strip()
            sections.append(f"\n## {label}\n{body or '(no output)'}")
        except (FileNotFoundError, subprocess.TimeoutExpired, OSError) as exc:
            sections.append(f"\n## {label}\n(unavailable: {type(exc).__name__}: {exc})")

    _run("pip freeze", [sys.executable, "-m", "pip", "freeze"])
    _run("nvidia-smi", ["nvidia-smi"])

    # flash-attn's wheel is built against a specific torch/CUDA/ABI; the version
    # string alone does not say which, so record both the version and the file.
    fa: list[str] = []
    try:
        import importlib.metadata as md

        fa.append(f"version: {md.version('flash_attn')}")
    except Exception:  # noqa: BLE001
        fa.append("version: (not installed)")
    try:
        import flash_attn  # type: ignore

        fa.append(f"module: {getattr(flash_attn, '__file__', '?')}")
    except Exception as exc:  # noqa: BLE001
        fa.append(f"import: failed ({type(exc).__name__})")
    sections.append("\n## flash-attn\n" + "\n".join(fa))

    out.write_text("\n".join(sections) + "\n")
    logger.info("wrote environment snapshot: %s", out)
    return out


def dataset_revision(dataset: Any) -> dict[str, Any]:
    """Which slice of which dataset a run saw.

    Takes a SonataDataset. Includes the load report, so a run that quietly
    filtered down to 12 episodes says so in its own artifact.
    """
    try:
        info = dataset.info
        revision = {
            "subset_root": str(dataset.subset_root),
            "codebase_version": info.get("codebase_version"),
            "total_episodes_in_subset": info.get("total_episodes"),
            "total_frames_in_subset": info.get("total_frames"),
            "fps": info.get("fps"),
            "splits": info.get("splits"),
            "video_keys": dict(dataset.video_keys),
        }
        manifest = Path(dataset.cfg.root) / "download_manifest.json"
        if manifest.exists():
            revision["download_manifest"] = json.loads(manifest.read_text())
        revision["load_report"] = dataset.load_report()
        revision["total_episodes"] = revision["load_report"].get("episodes_kept")
    except Exception as exc:  # noqa: BLE001 -- recorded, never fatal
        revision = {"error": f"{type(exc).__name__}: {exc}"}
    return revision


def capture(
    run_name: str,
    *,
    dataset_cfg: Any = None,
    embodiment_cfg: Any = None,
    train_cfg: dict[str, Any] | None = None,
    eval_cfg: dict[str, Any] | None = None,
    dataset: Any = None,
) -> RunConfig:
    """Build a RunConfig from the loaded configs and, optionally, a live dataset."""
    ds = dataset_cfg.to_dict() if dataset_cfg is not None else {}
    em = embodiment_cfg.to_dict() if embodiment_cfg is not None else {}

    cfg = RunConfig(
        run_name=run_name,
        created_at=_dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        dataset=ds,
        embodiment=em,
        train=dict(train_cfg or {}),
        eval=dict(eval_cfg or {}),
        streams=list(ds.get("streams", em.get("streams", []))),
        horizon=int(ds.get("horizon", em.get("action_horizon", 0)) or 0),
        chunk_end_policy=str(ds.get("chunk_end_policy", "")),
        state_dropout_prob=float(em.get("state_dropout_prob", float("nan"))),
        embodiment_tag=str(em.get("tag", "")),
        base_model=str(em.get("base_model", "")),
        recipe_deviations=_recipe_deviations(train_cfg, embodiment_cfg),
        sonata_groot_commit=git_commit(Path(__file__)),
        gr00t_h_commit=gr00t_h_commit(),
        dataset_revision=dataset_revision(dataset) if dataset is not None else {},
        split_hashes=split_hashes(dataset) if dataset is not None else {},
        environment=environment_report(),
    )
    return cfg


def _recipe_deviations(train_cfg: dict[str, Any] | None, embodiment_cfg: Any) -> dict[str, Any]:
    """Delegate to train.recipe_deviations, tolerating a missing train config."""
    if not train_cfg or embodiment_cfg is None:
        return {}
    try:
        from .train import recipe_deviations

        return recipe_deviations(train_cfg, embodiment_cfg)
    except Exception as exc:  # noqa: BLE001 -- provenance must never be fatal
        logger.warning("could not compute recipe deviations: %s", exc)
        return {}


def load_all_configs(config_dir: str | Path | None = None) -> dict[str, Any]:
    """Load all four config files. Used by every script's entry point."""
    import yaml

    from .dataset import load_dataset_config
    from .embodiment import load_embodiment_config

    if config_dir is None:
        config_dir = Path(__file__).resolve().parents[2] / "configs"
    config_dir = Path(config_dir)

    train_path = config_dir / "train.yaml"
    eval_path = config_dir / "eval.yaml"
    return {
        "dataset": load_dataset_config(config_dir / "dataset.yaml"),
        "embodiment": load_embodiment_config(config_dir / "embodiment.yaml"),
        "train": yaml.safe_load(train_path.read_text()) or {} if train_path.exists() else {},
        "eval": yaml.safe_load(eval_path.read_text()) or {} if eval_path.exists() else {},
        "config_dir": config_dir,
    }
