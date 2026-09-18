"""Checkpoint retention: keep the best-by-validation, delete the rest.

The rule the project already commits to is "select on val, never on test", so a
checkpoint is "better" only by its validation metric. This prunes a training
output directory down to the best val checkpoint (plus, optionally, the most
recent few, in case the latest has not been evaluated yet).

Deliberately conservative, because deleting weights is irreversible:

- **dry-run by default.** Nothing is removed unless ``apply=True``.
- **never deletes the best**, and never leaves the directory with zero
  checkpoints.
- **never deletes an unevaluated checkpoint.** A checkpoint with no validation
  score is kept, not guessed at — you cannot know it is worse than the best
  until you have scored it.
- **only touches ``checkpoint-<int>`` directories** under the given run dir, and
  honours an explicit protect list. It does not reach into ``checkpoints/best/``
  or anywhere else.

GR00T-H's own ``save_total_limit`` prunes by *recency* during training; this
prunes by *val quality* afterwards. Use both: recency keeps the run bounded,
this keeps the winner.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
from pathlib import Path
import re
import shutil
from typing import Any

logger = logging.getLogger(__name__)

_CKPT_RE = re.compile(r"^checkpoint-(\d+)$")


# Resume-only artifacts. Roughly 17 of a 23 GB GR00T-H checkpoint: AdamW moments
# (2 x fp32 x 1.42B trainable) plus fp32 master weights, which DeepSpeed ZeRO-2
# writes under `global_step<N>/`. None of it is needed to *load* the model for
# evaluation or for Project 2 -- only to continue training.
OPTIMIZER_PATTERNS = (
    "global_step*",        # DeepSpeed ZeRO shards -- the bulk
    "optimizer.pt", "optimizer_*.pt", "optim_states*.pt",
    "scheduler.pt", "rng_state*.pth", "latest",
)

# A checkpoint is only strippable if something loadable survives.
WEIGHT_PATTERNS = ("*.safetensors", "pytorch_model*.bin")


def _matching(directory: Path, patterns: tuple[str, ...]) -> list[Path]:
    hits: list[Path] = []
    for pattern in patterns:
        hits.extend(sorted(directory.glob(pattern)))
    return hits


def _size_bytes(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def optimizer_artifacts(checkpoint_dir: str | Path) -> list[Path]:
    """Resume-only files/dirs in one checkpoint. Inspect before deleting."""
    return _matching(Path(checkpoint_dir), OPTIMIZER_PATTERNS)


def strip_optimizer(
    checkpoint_dir: str | Path, *, apply: bool = False
) -> dict[str, Any]:
    """Drop resume-only state, keeping the loadable weights. Dry-run by default.

    Turns a ~23 GB training checkpoint into a ~6 GB weights-only one. The result
    can still be evaluated and packaged for Project 2, but **cannot be resumed
    from** -- so never strip the checkpoint you might continue training from.

    Refuses to strip a directory with no weights file, so a mislabelled path
    cannot be emptied.
    """
    d = Path(checkpoint_dir)
    assert d.is_dir(), f"not a directory: {d}"
    weights = _matching(d, WEIGHT_PATTERNS)
    assert weights, (
        f"{d} has no {WEIGHT_PATTERNS} weights file; refusing to strip it — "
        f"this may not be a checkpoint directory."
    )

    targets = optimizer_artifacts(d)
    freed = sum(_size_bytes(t) for t in targets)
    report = {
        "checkpoint": str(d),
        "weights_kept": [w.name for w in weights],
        "removed": [t.name for t in targets],
        "freed_bytes": freed,
        "freed_gb": round(freed / 2**30, 2),
        "dry_run": not apply,
        "resumable_after": False if targets else True,
    }
    if apply:
        for t in targets:
            if t.is_dir():
                shutil.rmtree(t)
            else:
                t.unlink()
        logger.info("stripped %s, freed %.1f GB", d, freed / 2**30)
    return report


def find_checkpoints(run_dir: str | Path) -> dict[int, Path]:
    """{step: path} for every ``checkpoint-<int>`` directory in ``run_dir``."""
    run_dir = Path(run_dir)
    out: dict[int, Path] = {}
    if not run_dir.exists():
        return out
    for p in run_dir.iterdir():
        m = _CKPT_RE.match(p.name)
        if p.is_dir() and m:
            out[int(m.group(1))] = p
    return out


@dataclass
class PruneReport:
    best_step: int | None
    best_score: float | None
    kept: list[int]
    deleted: list[int]
    kept_unscored: list[int]
    kept_recent: list[int]
    protected: list[int]
    dry_run: bool
    kept_best: list[int] = field(default_factory=list)
    freed_paths: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


def choose_deletions(
    steps: list[int],
    scores: dict[int, float],
    *,
    lower_is_better: bool = True,
    keep_best: int = 1,
    keep_last: int = 1,
    protect: tuple[int, ...] = (),
) -> PruneReport:
    """Decide which checkpoint steps to keep and which to delete. Pure.

    Keeps: the ``keep_best`` best-scoring steps, the ``keep_last`` most recent
    steps, every step with no score, and anything in ``protect``. Deletes the
    rest.

    ``keep_best`` defaults to 1, which is the original behaviour. Raise it to
    keep a runner-up: on a 2,000-step save schedule the top two are often
    within the run-to-run noise floor of each other, and the second one is what
    you reach for when the first turns out to have been scored on a stale eval.

    Ties are broken by step number, lowest first -- an earlier checkpoint at
    the same score is the cheaper one to have reached and the less overfit.
    """
    steps = sorted(steps)
    scored = {s: scores[s] for s in steps if s in scores}
    unscored = [s for s in steps if s not in scores]
    assert keep_best >= 1, "keep_best must be at least 1"

    best_step = best_score = None
    ranked: list[int] = []
    if scored:
        ranked = sorted(
            scored, key=lambda s: (scores[s] if lower_is_better else -scores[s], s)
        )
        best_step = ranked[0]
        best_score = scored[best_step]

    recent = steps[-keep_last:] if keep_last > 0 else []
    top = ranked[:keep_best]
    keep = set(unscored) | set(recent) | set(protect) | set(top)

    delete = [s for s in steps if s not in keep]
    return PruneReport(
        best_step=best_step, best_score=best_score,
        kept=sorted(keep), deleted=sorted(delete),
        kept_unscored=sorted(unscored),
        kept_recent=sorted(set(recent)),
        kept_best=sorted(top),
        protected=sorted(set(protect)),
        dry_run=True,
    )


def prune(
    run_dir: str | Path,
    scores: dict[int, float],
    *,
    lower_is_better: bool = True,
    keep_best: int = 1,
    keep_last: int = 1,
    protect: tuple[int, ...] = (),
    apply: bool = False,
) -> PruneReport:
    """Prune ``run_dir`` to its best-by-val checkpoints. Dry-run unless ``apply``.

    ``scores`` maps checkpoint step -> validation metric (lower is better by
    default). ``keep_best`` says how many of the top-scoring checkpoints to
    keep. Returns a report; with ``apply=True`` the deleted checkpoints are
    removed from disk.
    """
    ckpts = find_checkpoints(run_dir)
    assert ckpts, f"no checkpoint-<step> directories under {run_dir}"

    report = choose_deletions(
        list(ckpts), scores, lower_is_better=lower_is_better,
        keep_best=keep_best, keep_last=keep_last, protect=protect,
    )
    report.dry_run = not apply

    # Safety: never leave zero checkpoints.
    if len(report.deleted) >= len(ckpts):
        raise AssertionError(
            f"refusing to delete all {len(ckpts)} checkpoints. Provide a val "
            f"score so a best can be kept, or raise --keep-last."
        )

    if apply:
        for step in report.deleted:
            path = ckpts[step]
            logger.info("deleting %s", path)
            shutil.rmtree(path)
            report.freed_paths.append(str(path))
    return report
