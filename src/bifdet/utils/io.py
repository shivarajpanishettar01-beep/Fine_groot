"""Paths, config loading and result-file I/O.

Rule (AGENT_CONTEXT.md): never invent a number. Every reader here raises `MissingResult` when a result file is
absent; nothing falls back to a default value.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import yaml

REPO = Path(__file__).resolve().parents[3]
CONFIGS = REPO / "configs"
RESULTS = REPO / "results"
SCORES = RESULTS / "scores"
CALIBRATION = RESULTS / "calibration"
FEATURES = RESULTS / "features"
TABLES = RESULTS / "tables"
FIGURES = RESULTS / "figures"
LABELS = REPO / "data" / "labels"
SPLITS = REPO / "data" / "splits"
REFERENCE = REPO / "reference"


class MissingResult(FileNotFoundError):
    """A result file a table, figure or check needs has not been produced yet."""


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


def score_name(method: str, task: str, split: str, seed: int = 0) -> str:
    """One file stem per (method, task, split, seed): results/scores/<stem>.parquet, results/calibration/<stem>.json."""
    return f"{method}__{task}__{split}__seed{seed}"
