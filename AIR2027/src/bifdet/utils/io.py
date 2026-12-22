"""Paths, config loading and result-file I/O.

Rule (AGENT_CONTEXT.md): never invent a number. Every reader here raises `MissingResult` when a result file is
absent; nothing falls back to a default value.

Runs. `BIFDET_RUN` selects the dataset: unset or "pilot" = the ten pilot episodes (data/labels, data/splits,
results/); "v2" (or v2b, v3, ...) = data/<run>/labels, data/<run>/splits and results/<run>/. Every script takes its
paths from here, so a new run can neither read nor overwrite the pilot's files.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import yaml

REPO = Path(__file__).resolve().parents[3]
CONFIGS = REPO / "configs"
RUN = os.environ.get("BIFDET_RUN", "").strip() or "pilot"
if RUN != "pilot" and not re.fullmatch(r"v\d\w*", RUN):
    raise ValueError(f"BIFDET_RUN={RUN!r}: use 'pilot' or a version such as 'v2'")
IS_PILOT = RUN == "pilot"
RESULTS = REPO / "results" if IS_PILOT else REPO / "results" / RUN
_DATA = REPO / "data" if IS_PILOT else REPO / "data" / RUN
SCORES = RESULTS / "scores"
CALIBRATION = RESULTS / "calibration"
FEATURES = RESULTS / "features"
TABLES = RESULTS / "tables"
FIGURES = RESULTS / "figures"
LABELS = _DATA / "labels"
SPLITS = _DATA / "splits"
REFERENCE = REPO / "reference"


class MissingResult(FileNotFoundError):
    """A result file a table, figure or check needs has not been produced yet."""


def pilot_only(script: str) -> None:
    """Refuse to run a script whose sessions, episodes or captions are those of the pilot."""
    if not IS_PILOT:
        raise SystemExit(f"{script} describes the pilot data only; unset BIFDET_RUN (now {RUN!r}) to run it")


def dataset_root(arg: str | Path | None) -> Path:
    """The labelled dataset: `--dataset` if given, else (pilot only) `labelled_dataset` of configs/paths.yaml."""
    if arg is not None:
        return Path(arg)
    if not IS_PILOT:
        raise SystemExit(f"BIFDET_RUN={RUN}: pass --dataset (configs/paths.yaml points at the pilot data)")
    return paths_config()["labelled_dataset"]


def ssd_root() -> Path:
    """The data SSD. `BIFDET_SSD_ROOT` overrides; else `/media/user/Extreme SSD` (the documented mount)."""
    p = Path(os.environ.get("BIFDET_SSD_ROOT", "/media/user/Extreme SSD"))
    if not p.is_dir():
        raise FileNotFoundError(
            f"data SSD not found at {p}. Mount it there, or set BIFDET_SSD_ROOT (e.g. '/media/user/Extreme SSD1').")
    return p


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path) as fh:
        return yaml.safe_load(fh) or {}


def paths_config() -> dict[str, Path]:
    """configs/paths.yaml with `{ssd}` expanded to `ssd_root()`."""
    raw = load_yaml(CONFIGS / "paths.yaml")
    out: dict[str, Path] = {}
    for k, v in raw.items():
        v = str(v)
        if "{ssd}" in v:
            v = v.replace("{ssd}", str(ssd_root()))
        p = Path(v)
        out[k] = p if p.is_absolute() else REPO / p
    return out


def require(path: str | Path, what: str = "result") -> Path:
    """Return `path` if it exists, else raise `MissingResult` naming what produces it."""
    p = Path(path)
    if not p.exists():
        raise MissingResult(f"missing {what}: {p}")
    return p


def read_json(path: str | Path) -> Any:
    return json.loads(require(path).read_text())


def write_json(path: str | Path, obj: Any) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, default=_default))
    return p


def _default(o: Any) -> Any:
    import numpy as np

    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def feature_name(method: str, seed: int, task: str | None = None, split: str | None = None) -> str:
    """File stem of a trained encoder's features and weights. The seed is always in it, so seeds never overwrite."""
    return "__".join([method, *(x for x in (task, split) if x), f"seed{seed}"])


def score_name(method: str, task: str, split: str, seed: int = 0) -> str:
    """One file stem per (method, task, split, seed): results/scores/<stem>.parquet, results/calibration/<stem>.json."""
    return f"{method}__{task}__{split}__seed{seed}"
