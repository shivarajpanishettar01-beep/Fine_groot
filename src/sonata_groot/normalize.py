"""Temporal z-score normalisation of action chunks.

Open-H paper, Table S2: action normalisation is a **temporal z-score**.
Statistics are computed per action dimension *and per temporal step within the
chunk*, then z-scored and clipped to [-5, 5].

The per-timestep part is the easy-to-miss detail
-------------------------------------------------
A reference-relative chunk accumulates displacement from the chunk start. Step
1 is 33 ms into the future and moves about 0.35 mm; step 50 is 1.67 s ahead and
has moved roughly two orders of magnitude further. One standard deviation for the
whole chunk is dominated by the late steps, so the early ones get divided by a
number far larger than their own spread and arrive at the loss as near-zero.
The model then has no gradient signal distinguishing "move 0.1 mm" from "move
0.2 mm" -- which is the entire near-future prediction problem.

Statistics therefore have shape `(horizon, n_dims)`, not `(n_dims,)`. GR00T-H
reaches the same conclusion independently: its `temporal_stats.json` is
`(horizon, dim)` and `open_h/docs/data_preparation.md` gives the same reasoning.

Fitting
-------
On the training split only. Never on validation or test: statistics carry the
distribution of whatever they were fitted on, and fitting on the evaluation
data leaks it into every normalised target. `fit_from_dataset` refuses any
split but train unless explicitly overridden, and records what it fitted on.

Accumulation is streaming (Welford, with Chan's parallel merge for batches), so
600 episodes of chunks never have to be in memory at once and the near-constant
rot6d columns do not lose precision to cancellation.

Clipping
--------
[-5, 5] after z-scoring. Five standard deviations of a per-timestep
distribution is well outside anything the probe does; what lands beyond it is a
tracking glitch or a logging artefact, and letting it through would dominate a
squared loss. Clipping is *not* invertible -- `denormalize(normalize(x))`
recovers `x` only where `x` was inside the clip range, and
`clipped_fraction()` reports how often it was not.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np

from . import actions as A


logger = logging.getLogger(__name__)


CLIP = 5.0
"""Open-H paper Table S2: z-scores are clipped to [-5, 5]."""

STD_FLOOR = 1e-8
"""Below this a dimension is constant and dividing by its spread is meaningless.

The rot6d block makes this concrete rather than hypothetical: at step 1 the
relative rotation is almost exactly identity, so columns 3 and 7 sit at 1.0 with
essentially no variance. Without a floor their z-scores are numerical noise
amplified without bound.
"""


@dataclass
class TemporalStats:
    """Per-timestep, per-dimension mean and standard deviation.

    `mean` and `std` are both `(horizon, n_dims)`. A `(n_dims,)` array here is
    the bug this class exists to prevent, so the shape is asserted on
    construction and again on load.
    """

    mean: np.ndarray
    std: np.ndarray
    n_samples: int
    clip: float = CLIP
    fitted_on: str = ""
    horizon_seconds: float = 0.0

    def __post_init__(self) -> None:
        self.mean = np.asarray(self.mean, dtype=np.float64)
        self.std = np.asarray(self.std, dtype=np.float64)
        assert self.mean.ndim == 2, (
            f"mean must be (horizon, n_dims), got {self.mean.shape}. A 1-D "
            f"array means statistics were pooled across the chunk, which "
            f"blurs every near-future prediction."
        )
        assert self.mean.shape == self.std.shape, (
            f"mean {self.mean.shape} and std {self.std.shape} disagree"
        )
        assert np.all(self.std > 0), "std must be strictly positive after flooring"
        assert self.n_samples > 0, "no chunks were seen"

    @property
    def horizon(self) -> int:
        return int(self.mean.shape[0])

    @property
    def n_dims(self) -> int:
        return int(self.mean.shape[1])

    # -- persistence ------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
            "n_samples": int(self.n_samples),
            "clip": float(self.clip),
            "fitted_on": self.fitted_on,
            "horizon": self.horizon,
            "n_dims": self.n_dims,
            "horizon_seconds": self.horizon_seconds,
        }

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2))
        return path

    @classmethod
    def load(cls, path: str | Path) -> "TemporalStats":
        data = json.loads(Path(path).read_text())
        return cls(
            mean=np.asarray(data["mean"], dtype=np.float64),
            std=np.asarray(data["std"], dtype=np.float64),
            n_samples=int(data["n_samples"]),
            clip=float(data.get("clip", CLIP)),
            fitted_on=str(data.get("fitted_on", "")),
            horizon_seconds=float(data.get("horizon_seconds", 0.0)),
        )

    def to_groot_temporal_stats(self, action_key: str = "eef_pose") -> dict[str, Any]:
        """The same statistics in GR00T-H's `meta/temporal_stats.json` layout.

        GR00T-H generates this itself during dataset preparation; this exists so
        the two can be compared. If they disagree by more than float noise, one
        of the two pipelines is chunking differently, and that is worth knowing
        before a training run rather than after.
        """
        return {
            "action": {
                action_key: {
                    "mean": self.mean.tolist(),
                    "std": self.std.tolist(),
                    "q02": (self.mean - 2.0 * self.std).tolist(),
                    "q98": (self.mean + 2.0 * self.std).tolist(),
                }
            }
        }


# --------------------------------------------------------------------------
# Fitting
# --------------------------------------------------------------------------


class TemporalStatsAccumulator:
    """Streaming mean and variance over chunks of identical shape.

    Uses Welford's algorithm, with Chan's parallel merge for batches, rather
    than accumulating sums and sums of squares. The naive form computes
    `E[x^2] - E[x]^2`, which cancels catastrophically when the mean is large
    relative to the spread -- and that is not a hypothetical here. The rot6d
    block at early horizon steps sits at exactly the identity: mean 1.0, spread
    of order 1e-6. The naive variance came out wrong in the fifth decimal there,
    which is precisely the region the floor is meant to handle cleanly.
    """

    def __init__(self, horizon: int, n_dims: int = A.RELATIVE_DIM):
        self.horizon = int(horizon)
        self.n_dims = int(n_dims)
        self._mean = np.zeros((self.horizon, self.n_dims), dtype=np.float64)
        self._m2 = np.zeros((self.horizon, self.n_dims), dtype=np.float64)
        self._n = 0

    def add(self, chunk: np.ndarray) -> None:
        chunk = np.asarray(chunk, dtype=np.float64)
        assert chunk.shape == (self.horizon, self.n_dims), (
            f"chunk is {chunk.shape}, accumulator expects "
            f"({self.horizon}, {self.n_dims})"
        )
        assert np.all(np.isfinite(chunk)), "chunk contains non-finite values"
        self._n += 1
        delta = chunk - self._mean
        self._mean += delta / self._n
        self._m2 += delta * (chunk - self._mean)

    def add_batch(self, chunks: np.ndarray) -> None:
        chunks = np.asarray(chunks, dtype=np.float64)
        assert chunks.ndim == 3 and chunks.shape[1:] == (self.horizon, self.n_dims), (
            f"batch is {chunks.shape}, expected (S, {self.horizon}, {self.n_dims})"
        )
        assert np.all(np.isfinite(chunks)), "batch contains non-finite values"
        if chunks.shape[0] == 0:
            return

        n_b = chunks.shape[0]
        mean_b = chunks.mean(axis=0)
        m2_b = ((chunks - mean_b) ** 2).sum(axis=0)

        if self._n == 0:
            self._mean, self._m2, self._n = mean_b, m2_b, n_b
            return

        # Chan et al.'s parallel merge.
        n_a = self._n
        total = n_a + n_b
        delta = mean_b - self._mean
        self._mean = self._mean + delta * (n_b / total)
        self._m2 = self._m2 + m2_b + delta * delta * (n_a * n_b / total)
        self._n = total

    @property
    def n_samples(self) -> int:
        return self._n

    def result(self, *, fitted_on: str = "", clip: float = CLIP) -> TemporalStats:
        assert self._n > 0, (
            "no chunks were accumulated. Refusing to produce statistics from "
            "nothing -- check the split and the chunk-end policy."
        )
        mean = self._mean.copy()
        variance = np.maximum(self._m2 / self._n, 0.0)
        std = np.maximum(np.sqrt(variance), STD_FLOOR)

        n_floored = int(np.sum(std <= STD_FLOOR))
        if n_floored:
            logger.info(
                "%d of %d (timestep, dimension) cells have no variance and were "
                "floored; expected for the rot6d identity columns at early steps",
                n_floored, std.size,
            )
        return TemporalStats(
            mean=mean, std=std, n_samples=self._n, clip=clip, fitted_on=fitted_on,
            horizon_seconds=A.horizon_seconds(self.horizon),
        )


def fit(
    chunks: Iterable[np.ndarray],
    horizon: int = A.DEFAULT_HORIZON,
    n_dims: int = A.RELATIVE_DIM,
    *,
    fitted_on: str = "",
    clip: float = CLIP,
) -> TemporalStats:
    """Fit temporal statistics over an iterable of (horizon, n_dims) chunks."""
    accumulator = TemporalStatsAccumulator(horizon, n_dims)
    for item in chunks:
        item = np.asarray(item, dtype=np.float64)
        if item.ndim == 3:
            accumulator.add_batch(item)
        else:
            accumulator.add(item)
    return accumulator.result(fitted_on=fitted_on, clip=clip)


def fit_from_dataset(
    dataset: Any,
    *,
    split: str = "train",
    stride: int | None = None,
    max_episodes: int | None = None,
    allow_non_train: bool = False,
    clip: float = CLIP,
) -> TemporalStats:
    """Fit on a SonataDataset split. Train only, unless overridden explicitly.

    Args:
        allow_non_train: fitting on anything but train leaks the evaluation
            distribution into every normalised target. It is refused unless this
            is set, and the split that was used is recorded in the statistics.
    """
    assert split == "train" or allow_non_train, (
        f"refusing to fit normalisation statistics on split {split!r}. "
        f"Statistics carry the distribution of whatever they were fitted on, "
        f"and fitting on validation or test leaks it into every target. Pass "
        f"allow_non_train=True if this is deliberate."
    )

    cfg = dataset.cfg
    accumulator = TemporalStatsAccumulator(cfg.horizon, A.RELATIVE_DIM)
    for sample in dataset.iter_samples(
        split=split, stride=stride, max_episodes=max_episodes
    ):
        accumulator.add(sample.target)

    stats = accumulator.result(
        fitted_on=f"{split} ({accumulator.n_samples} chunks, "
        f"horizon {cfg.horizon}, policy {cfg.chunk_end_policy})",
        clip=clip,
    )
    logger.info(
        "fitted temporal stats on %s: %d chunks, shape %s",
        split, stats.n_samples, stats.mean.shape,
    )
    return stats


# --------------------------------------------------------------------------
# Applying
# --------------------------------------------------------------------------


def normalize(chunk: np.ndarray, stats: TemporalStats) -> np.ndarray:
    """Z-score a chunk with per-timestep statistics, then clip.

    Accepts (horizon, n_dims) or a batch (S, horizon, n_dims).
    """
    chunk = np.asarray(chunk, dtype=np.float64)
    _check_shape(chunk, stats)
    z = (chunk - stats.mean) / stats.std
    return np.clip(z, -stats.clip, stats.clip)


def denormalize(normalized: np.ndarray, stats: TemporalStats) -> np.ndarray:
    """Undo `normalize`, up to clipping.

    Exact for any value that was inside [-clip, clip] when normalised. Values
    beyond it were clamped and cannot be recovered -- by design, and reported by
    `clipped_fraction`.
    """
    normalized = np.asarray(normalized, dtype=np.float64)
    _check_shape(normalized, stats)
    return normalized * stats.std + stats.mean


def clipped_fraction(chunk: np.ndarray, stats: TemporalStats) -> float:
    """Fraction of entries the clip actually bit on.

    Report it after fitting. On well-behaved data this is a few parts in ten
    thousand; a percent or more means either the statistics are fitted on a
    different distribution than the data being normalised, or the trajectories
    contain jumps worth looking at directly.
    """
    chunk = np.asarray(chunk, dtype=np.float64)
    _check_shape(chunk, stats)
    z = (chunk - stats.mean) / stats.std
    return float(np.mean(np.abs(z) > stats.clip))


def _check_shape(array: np.ndarray, stats: TemporalStats) -> None:
    expected = (stats.horizon, stats.n_dims)
    if array.shape[-2:] != expected:
        raise ValueError(
            f"array is {array.shape}, statistics are for {expected}. A horizon "
            f"mismatch here means the statistics are stale: they are fitted "
            f"per timestep and are invalid at any other horizon."
        )
    if array.ndim not in (2, 3):
        raise ValueError(f"expected (H, D) or (S, H, D), got {array.shape}")


def iter_chunks(dataset: Any, split: str = "train", **kwargs: Any) -> Iterator[np.ndarray]:
    """Target chunks from a dataset split, for callers that want the raw stream."""
    for sample in dataset.iter_samples(split=split, **kwargs):
        yield sample.target
