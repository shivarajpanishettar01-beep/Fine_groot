"""Consolidate the 51 per-CT-case HKBU datasets into one LeRobot v2.1 dataset.

HKBU (OpenH_HKBU_Ultravision) ships as one small LeRobot dataset *per CT case*
(``ultravision_lab/3Dircadb1.1``, ``CRLM-CT-1001``, …), ~132 episodes each,
6,732 in total. Training wants a single dataset, so this re-indexes every
episode into one tree and merges the metadata.

Two decisions are baked in on purpose, both to avoid the leakage that bit the
TUM split:

1. **Split by case, not by pooled episode.** Whole CT cases go to train / val /
   test. Episodes within a case are near-duplicates (the same anatomy sampled
   along the skin, plus offset augmentations), so a pooled random split would
   put near-identical trajectories on both sides. Cases are assigned
   deterministically by sorted name, and global episode indices are laid out
   train-first so the split is three clean contiguous ranges.

2. **Canonical instructions.** ``episodes.jsonl`` carries the real per-episode
   instruction (the segment navigation text); the ``(offset N …)`` suffix is an
   augmentation tag, not a distinct instruction, so it is stripped. All episodes
   of one segment then share one task string — which is what language
   conditioning should key on.

What it does NOT do: change units or rotation encoding. HKBU stays native
(millimetres, xyz+quaternion) on disk. It is a *separate embodiment* from TUM,
so GR00T-H normalises it with its own stats; the mm→m + quat→Euler conversion
happens only in this repo's own reader (``DatasetConfig.pose_unit_scale`` +
``pose_source_column``), reversibly, at read time.

Videos are hardlinked into the new layout (near-zero disk); parquet is rewritten
because ``episode_index`` and ``task_index`` change.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import logging
import os
from pathlib import Path
import re
from typing import Any


logger = logging.getLogger(__name__)

VIDEO_KEY = "observation.images.ultrasound"
_OFFSET_RE = re.compile(r"\s*\(offset[^)]*\)\s*$", re.IGNORECASE)


def canonical_instruction(text: str) -> str:
    """Strip the ``(offset …)`` augmentation suffix from an instruction."""
    return _OFFSET_RE.sub("", str(text)).strip()


def assign_case_splits(
    cases: list[str], ratios: tuple[float, float, float] = (0.70, 0.15, 0.15)
) -> dict[str, str]:
    """Deterministically map whole cases to train/val/test by sorted name.

    Case-level, so no anatomy appears in two splits. Val and test get at least
    one case each when there are enough cases.
    """
    cases = sorted(cases)
    n = len(cases)
    n_train = max(1, round(ratios[0] * n))
    n_val = max(1, round(ratios[1] * n)) if n - n_train >= 2 else 0
    n_train = min(n_train, n - (n_val + (1 if n - n_train - n_val >= 1 else 0)))
    out: dict[str, str] = {}
    for i, c in enumerate(cases):
        if i < n_train:
            out[c] = "train"
        elif i < n_train + n_val:
            out[c] = "val"
        else:
            out[c] = "test"
    return out


@dataclass
class ConsolidationReport:
    cases: int
    episodes: int
    frames: int
    tasks: int
    split_cases: dict[str, int]
    split_episodes: dict[str, int]
    split_ranges: dict[str, str]
    out_root: str
    dry_run: bool = False

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


def _list_cases(src_root: Path) -> list[str]:
    return sorted(
        d.name for d in src_root.iterdir()
        if d.is_dir() and (d / "meta" / "info.json").exists()
    )


def _case_episodes(case_dir: Path) -> list[dict[str, Any]]:
    """Episode records for one case, ordered by episode_index."""
    jsonl = case_dir / "meta" / "episodes.jsonl"
    rows = [json.loads(l) for l in jsonl.read_text().splitlines() if l.strip()]
    return sorted(rows, key=lambda r: int(r["episode_index"]))


def _case_video(case_dir: Path, ep: int) -> Path:
    return case_dir / "videos" / f"episode_{ep:06d}" / f"{VIDEO_KEY}.mp4"


def _case_parquet(case_dir: Path, ep: int) -> Path:
    return case_dir / "data" / "chunk-000" / f"episode_{ep:06d}.parquet"


def consolidate(
    src_root: str | Path,
    out_root: str | Path,
    *,
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    link_videos: bool = True,
    dry_run: bool = False,
) -> ConsolidationReport:
    """Merge every per-case HKBU dataset under ``src_root`` into one at ``out_root``.

    ``src_root`` is the ``ultravision_lab`` directory holding the case folders.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    src_root = Path(src_root)
    out_root = Path(out_root)
    cases = _list_cases(src_root)
    assert cases, f"no case datasets (meta/info.json) under {src_root}"

    split_of = assign_case_splits(cases, ratios)
    # Lay out train cases first, then val, then test -> contiguous split ranges.
    order = (sorted(c for c in cases if split_of[c] == "train")
             + sorted(c for c in cases if split_of[c] == "val")
             + sorted(c for c in cases if split_of[c] == "test"))

    sample_info = json.loads((src_root / cases[0] / "meta" / "info.json").read_text())
    fps = sample_info.get("fps", 20)
    features = sample_info["features"]

    if not dry_run:
        (out_root / "meta").mkdir(parents=True, exist_ok=True)

    tasks: dict[str, int] = {}
    episodes_out: list[dict[str, Any]] = []
    stats_out: list[dict[str, Any]] = []
    case_manifest: dict[str, dict[str, Any]] = {}
    split_eps: dict[str, list[int]] = {"train": [], "val": [], "test": []}
    global_ep = 0
    total_frames = 0

    for case in order:
        case_dir = src_root / case
        split = split_of[case]
        case_eps: list[int] = []
        stats_by_idx = {}
        stats_path = case_dir / "meta" / "episodes_stats.jsonl"
        if stats_path.exists():
            for l in stats_path.read_text().splitlines():
                if l.strip():
                    r = json.loads(l)
                    stats_by_idx[int(r["episode_index"])] = r

        for rec in _case_episodes(case_dir):
            src_ep = int(rec["episode_index"])
            src_pq = _case_parquet(case_dir, src_ep)
            src_vid = _case_video(case_dir, src_ep)
            if not src_pq.exists() or not src_vid.exists():
                logger.warning("skip %s ep %d: missing parquet/video", case, src_ep)
                continue

            instr = canonical_instruction((rec.get("tasks") or [""])[0])
            tidx = tasks.setdefault(instr, len(tasks))
            length = int(rec.get("length", 0))
            total_frames += length

            if not dry_run:
                # Rewrite parquet: new episode_index + task_index, rest preserved.
                table = pq.read_table(src_pq)
                n = table.num_rows
                cols = {name: table.column(name) for name in table.column_names}
                cols["episode_index"] = pa.array([global_ep] * n, type=pa.int32())
                if "task_index" in cols:
                    cols["task_index"] = pa.array([tidx] * n, type=pa.int32())
                out_pq = (out_root / "data" / f"chunk-{global_ep // 1000:03d}"
                          / f"episode_{global_ep:06d}.parquet")
                out_pq.parent.mkdir(parents=True, exist_ok=True)
                pq.write_table(pa.table(cols), out_pq)

                # Hardlink the video (fall back to copy across devices).
                out_vid = (out_root / "videos" / f"episode_{global_ep:06d}"
                           / f"{VIDEO_KEY}.mp4")
                out_vid.parent.mkdir(parents=True, exist_ok=True)
                if out_vid.exists():
                    out_vid.unlink()
                try:
                    os.link(src_vid, out_vid)
                except OSError:
                    import shutil
                    shutil.copy2(src_vid, out_vid)

            ep_row = {
                "episode_index": global_ep,
                "tasks": [instr],
                "length": length,
                "segment": rec.get("segment"),
                "is_offset": rec.get("is_offset", False),
                "source_case": case,
                "source_episode_index": src_ep,
                "split": split,
            }
            episodes_out.append(ep_row)
            if src_ep in stats_by_idx:
                s = dict(stats_by_idx[src_ep])
                s["episode_index"] = global_ep
                stats_out.append(s)
            case_eps.append(global_ep)
            split_eps[split].append(global_ep)
            global_ep += 1

        case_manifest[case] = {"split": split, "episodes": case_eps,
                               "n": len(case_eps)}

    def _range(eps: list[int]) -> str:
        return f"{eps[0]}:{eps[-1] + 1}" if eps else "0:0"   # exclusive end

    split_ranges = {s: _range(sorted(split_eps[s])) for s in ("train", "val", "test")}

    report = ConsolidationReport(
        cases=len(cases), episodes=global_ep, frames=total_frames,
        tasks=len(tasks),
        split_cases={s: sum(1 for c in cases if split_of[c] == s)
                     for s in ("train", "val", "test")},
        split_episodes={s: len(split_eps[s]) for s in ("train", "val", "test")},
        split_ranges=split_ranges, out_root=str(out_root), dry_run=dry_run,
    )
    if dry_run:
        return report

    # ---- metadata ----
    (out_root / "meta" / "tasks.jsonl").write_text(
        "\n".join(json.dumps({"task_index": i, "task": t})
                  for t, i in sorted(tasks.items(), key=lambda kv: kv[1])) + "\n"
    )
    (out_root / "meta" / "episodes.jsonl").write_text(
        "\n".join(json.dumps(r) for r in episodes_out) + "\n"
    )
    if stats_out:
        (out_root / "meta" / "episodes_stats.jsonl").write_text(
            "\n".join(json.dumps(r) for r in stats_out) + "\n"
        )
    info = {
        "codebase_version": "v2.1",
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/episode_{episode_index:06d}/{video_key}.mp4",
        "fps": fps,
        "robot_type": "hkbu_ultravision_sim",
        "total_episodes": global_ep,
        "total_frames": total_frames,
        "total_chunks": (global_ep + 999) // 1000,
        "chunks_size": 1000,
        "splits": split_ranges,
        "features": features,
        "consolidated_from": "ultravision_lab (51 per-case datasets)",
        "split_policy": "by CT case (no anatomy in two splits)",
    }
    (out_root / "meta" / "info.json").write_text(json.dumps(info, indent=2) + "\n")
    (out_root / "meta" / "case_manifest.json").write_text(
        json.dumps(case_manifest, indent=2)
    )
    logger.info("consolidated %d episodes from %d cases -> %s",
                global_ep, len(cases), out_root)
    return report
