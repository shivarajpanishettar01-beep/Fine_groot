"""Deduplicate SonATA and re-split so no trajectory crosses train/val/test.

SonATA ships byte-identical episodes: the same recording re-indexed under two
episode numbers. Measured on the full subset, 100 groups (200 episodes) are
exact duplicates -- identical `action` trajectory *and* identical tpv/wrist/
ultrasound video (same md5) -- and 51 of those groups straddle the split
boundaries, so a val/test episode is a copy of a training episode. That is
train/eval leakage: a vision-only model can see the exact input->output pair at
training time.

`verify_dataset.py --fix-splits` handles a *different*, smaller bug (the
2-episode range off-by-one). This handles the duplicates.

The fix, deterministic and reversible:

  1. Fingerprint every episode from its pose trajectory; within a colliding
     fingerprint, **confirm byte-identity** (`np.allclose` on the full pose
     array) before calling anything a duplicate -- a fingerprint clash is not
     enough to drop data on.
  2. Keep one representative per group (lowest episode index) and drop the rest.
     Because only one copy survives, no duplicate content can cross splits.
  3. Rewrite `meta/info.json` splits to the retained episodes, in the same
     inclusive multi-range notation the loader already reads. Dropped episodes
     land in no split and are excluded by both this reader and GR00T-H's loader,
     without deleting a single file.

The original `info.json` is backed up and a `meta/dedup.json` provenance record
is written. Nothing is deleted from disk; the change is a split rewrite that a
restore of the backup fully undoes.

Reads pose columns only -- no video decode, no GPU.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

from . import actions as A


logger = logging.getLogger(__name__)

# Fingerprint quantisation (only groups candidates; identity is confirmed
# exactly afterwards, so these tolerances never cause a false drop).
POSE_TOL_MM = 1.0
PATH_TOL_MM = 5.0
IDENTITY_ATOL = 1e-8   # metres / radians; SonATA duplicates are bit-exact


@dataclass
class DedupPlan:
    groups: list[list[int]]              # verified byte-identical groups
    cross_split_groups: list[dict[str, Any]]
    keep: list[int]                      # representatives (one per group)
    drop: list[int]                      # redundant copies to exclude
    split_before: dict[str, list[int]]
    split_after: dict[str, list[int]]

    def summary(self) -> dict[str, Any]:
        return {
            "n_duplicate_groups": len(self.groups),
            "n_cross_split_groups": len(self.cross_split_groups),
            "n_episodes_dropped": len(self.drop),
            "dropped": self.drop,
            "cross_split_groups": self.cross_split_groups,
            "split_sizes_before": {k: len(v) for k, v in self.split_before.items()},
            "split_sizes_after": {k: len(v) for k, v in self.split_after.items()},
        }


def _fingerprint(poses: np.ndarray) -> tuple:
    xyz = poses[:, 0:3] * 1000.0
    path = float(np.linalg.norm(np.diff(xyz, axis=0, prepend=0.0), axis=1).sum())
    return (
        tuple(np.round(xyz[0] / POSE_TOL_MM).astype(int)),
        tuple(np.round(xyz[-1] / POSE_TOL_MM).astype(int)),
        poses.shape[0],
        int(round(path / PATH_TOL_MM)),
    )


def find_duplicate_groups(dataset) -> list[list[int]]:
    """Groups of episodes with byte-identical pose trajectories, over ALL episodes.

    Deliberately ignores the phantom filter: duplicates must be found across the
    whole subset, because the splits are defined over the whole subset. Only
    groups confirmed bit-identical are returned.
    """
    ranges = dataset.split_ranges()
    all_eps = sorted(set(int(e) for idx in ranges.values() for e in idx.tolist()))

    buckets: dict[tuple, list[int]] = defaultdict(list)
    for ep in all_eps:
        try:
            poses = dataset.absolute_pose(ep)
        except (FileNotFoundError, AssertionError):
            continue
        if poses.shape[0] >= 2:
            buckets[_fingerprint(poses)].append(ep)

    groups: list[list[int]] = []
    for members in buckets.values():
        if len(members) < 2:
            continue
        # Confirm identity exactly; partition the fingerprint bucket into
        # equivalence classes of truly-identical trajectories.
        remaining = list(members)
        while remaining:
            head = remaining.pop(0)
            ref = dataset.absolute_pose(head)
            same = [head]
            rest = []
            for other in remaining:
                p = dataset.absolute_pose(other)
                if p.shape == ref.shape and np.allclose(p, ref, atol=IDENTITY_ATOL):
                    same.append(other)
                else:
                    rest.append(other)
            if len(same) > 1:
                groups.append(sorted(same))
            remaining = rest
    return sorted(groups)


def plan(dataset) -> DedupPlan:
    """Which episodes to keep and drop, and the resulting splits. No writes."""
    ranges = {k: v.tolist() for k, v in dataset.split_ranges().items()}
    split_of = {}
    for name, idx in ranges.items():
        for e in idx:
            split_of[int(e)] = name

    groups = find_duplicate_groups(dataset)
    keep: list[int] = []
    drop: list[int] = []
    cross: list[dict[str, Any]] = []
    for g in groups:
        rep = g[0]                       # deterministic: lowest index survives
        keep.append(rep)
        drop.extend(g[1:])
        splits = sorted({split_of.get(e, "unassigned") for e in g})
        if len(splits) > 1:
            cross.append({"episodes": g, "splits": splits, "kept": rep})

    drop_set = set(drop)
    after = {
        name: [int(e) for e in idx if int(e) not in drop_set]
        for name, idx in ranges.items()
    }
    return DedupPlan(
        groups=groups, cross_split_groups=cross,
        keep=sorted(keep), drop=sorted(drop),
        split_before={k: list(v) for k, v in ranges.items()},
        split_after=after,
    )


def ranges_to_string(indices: list[int]) -> str:
    """Compress a sorted int list to inclusive comma-separated ranges: '0:80,82:1676'."""
    if not indices:
        return ""
    idx = sorted(set(int(i) for i in indices))
    parts, start, prev = [], idx[0], idx[0]
    for v in idx[1:]:
        if v == prev + 1:
            prev = v
            continue
        parts.append(f"{start}:{prev}")
        start = prev = v
    parts.append(f"{start}:{prev}")
    return ",".join(parts)


def apply_dedup(dataset, *, dry_run: bool = False) -> dict[str, Any]:
    """Rewrite info.json splits to exclude duplicate copies. Reversible.

    Backs up info.json once and writes meta/dedup.json. Asserts afterwards that
    no duplicate group survives across two splits.
    """
    p = plan(dataset)
    result = p.summary()
    result["dry_run"] = dry_run
    if not p.drop:
        result["note"] = "no byte-identical duplicates found; nothing to do"
        return result

    info_path = dataset.subset_root / "meta" / "info.json"
    info = json.loads(info_path.read_text())

    rewritten = {}
    for key in info["splits"]:
        after = p.split_after.get(key.lower(), [])
        rewritten[key] = ranges_to_string(after)

    if dry_run:
        result["would_write_splits"] = rewritten
        return result

    backup = info_path.with_suffix(".json.predup")
    if not backup.exists():
        backup.write_text(info_path.read_text())
    info["splits"] = rewritten
    info_path.write_text(json.dumps(info, indent=4) + "\n")

    dedup_meta = {
        "tool": "sonata_groot.dedup",
        "groups": p.groups,
        "kept": p.keep,
        "dropped": p.drop,
        "cross_split_groups": p.cross_split_groups,
        "splits_before": {k: len(v) for k, v in p.split_before.items()},
        "splits_after": {k: len(v) for k, v in p.split_after.items()},
        "info_backup": backup.name,
    }
    (dataset.subset_root / "meta" / "dedup.json").write_text(
        json.dumps(dedup_meta, indent=2)
    )

    # Confirm the rewrite: reload and check no duplicate group spans splits now.
    dataset.info = json.loads(info_path.read_text())
    dataset._split_convention_logged = None
    dataset._episodes = None
    new_ranges = {k: set(v.tolist()) for k, v in dataset.split_ranges().items()}
    for g in p.groups:
        present = [e for e in g if any(e in s for s in new_ranges.values())]
        splits_now = {name for name, s in new_ranges.items()
                      for e in present if e in s}
        assert len(splits_now) <= 1, (
            f"duplicate group {g} still spans {splits_now} after dedup"
        )
    result["wrote_splits"] = rewritten
    result["info_backup"] = backup.name
    result["dedup_meta"] = "meta/dedup.json"
    return result
