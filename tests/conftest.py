"""Shared fixtures and dataset discovery for the test suite.

Markers (declared in pyproject.toml):

    needs_data  the SonATA dataset must be on local disk (workstation only)
    needs_gpu   a CUDA GPU and the GR00T-H stack must be present

A bare ``pytest`` runs neither, so the pure-logic tests are meaningful on a
laptop. ``pytest -m needs_data`` runs the real-data tests.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest


def _dataset_root() -> Path | None:
    """Resolve the SonATA dataset root, or None if it is not present.

    Order of precedence:
      1. $SONATA_ROOT
      2. the `root` field of configs/dataset.yaml
    """
    env = os.environ.get("SONATA_ROOT")
    if env:
        p = Path(env).expanduser()
        return p if p.exists() else None

    cfg = Path(__file__).resolve().parents[1] / "configs" / "dataset.yaml"
    if not cfg.exists():
        return None
    try:
        import yaml
    except ImportError:
        return None
    data = yaml.safe_load(cfg.read_text()) or {}
    root = data.get("root")
    if not root:
        return None
    p = Path(str(root)).expanduser()
    return p if p.exists() else None


@pytest.fixture(scope="session")
def dataset_root() -> Path:
    """The SonATA dataset root. Skips the test if the data is not on disk."""
    root = _dataset_root()
    if root is None:
        pytest.skip(
            "SonATA dataset not found. Set SONATA_ROOT or configs/dataset.yaml:root."
        )
    return root


@pytest.fixture
def rng() -> np.random.Generator:
    """Deterministic RNG. Seeded per test so failures reproduce."""
    return np.random.default_rng(20260826)


def synthetic_trajectory(
    rng: np.random.Generator,
    n_frames: int = 200,
    *,
    step_m: float = 1.37e-4,
    step_rad: float = 2.0e-3,
    start_euler: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> np.ndarray:
    """A SonATA-shaped absolute pose trajectory: (T, 6), wrapped Euler.

    Defaults are the same order as the measured arm-subset motion scale
    (median 0.354 mm of probe translation per 30 Hz step).
    """
    xyz = np.cumsum(rng.normal(0.0, step_m, (n_frames, 3)), axis=0)
    eul_cont = np.cumsum(rng.normal(0.0, step_rad, (n_frames, 3)), axis=0)
    eul_cont += np.asarray(start_euler, dtype=np.float64)
    # Store wrapped, exactly as SonATA does.
    from sonata_groot.actions import wrap_to_pi

    return np.concatenate([xyz, wrap_to_pi(eul_cont)], axis=1)
