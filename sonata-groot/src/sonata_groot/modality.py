"""Generate the `meta/modality.json` GR00T-H reads, and make language work.

`modality.json` maps raw parquet columns and index ranges onto the named keys a
ModalityConfig refers to. Two things about it are easy to get wrong.

**Index semantics.** `start` and `end` are offsets *within the named
`original_key` column*, not into some concatenated vector. That is why all three
state entries below start at 0: `joint_angles` is `observation.state[0:7]`,
`force_torque` is `observation.meta.force_torque[0:6]`, and `eef_pose` is
`action[0:6]`. Reading them as offsets into one flat state vector produces
plausible-looking garbage.

**Language does not come from modality.json.** This project started from the
assumption that adding an `annotation` group would route `instruction.text`,
`instruction.task` and `instruction.sub_task` to the model. It does not.
`LeRobotEpisodeLoader.create_language_from_meta` accepts exactly two language
keys:

    "task"      -> random.choice(episode_meta["tasks"])   (episodes.jsonl)
    "sub_task"  -> episode_meta["sub_tasks"], a list of {start, end, text}

Both are read from `meta/episodes.jsonl`; anything else raises
`ValueError: Language key ... not supported`. SonATA ships `tasks` but not
`sub_tasks`, so `task` works out of the box and `sub_task` needs the episode
metadata to be augmented first -- which `add_sub_task_annotations` does, from
the `instruction.sub_task` column that is already in the parquet.

An `annotation` group can still be written for documentation (the loader
ignores unknown top-level keys), but it is off by default precisely because it
looks like it is doing something.

Checked against GR00T-H commit d8369db.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Sequence

logger = logging.getLogger(__name__)


VIDEO_KEY_PREFIX = "observation.images."

# The shipped mapping, from
# open_h/embodiments/tum_sonata_franka/modality.json. Reproduced here so that
# generation and verification use the same source of truth.
SONATA_STATE_GROUPS: dict[str, dict[str, Any]] = {
    # No original_key: falls back to DEFAULT_COLUMN_NAMES["state"], which is
    # "observation.state".
    "joint_angles": {"start": 0, "end": 7},
    "force_torque": {
        "start": 0,
        "end": 6,
        "original_key": "observation.meta.force_torque",
    },
    # The state leak, in one line: the model's notion of "where the probe is
    # now" is read out of the same column that supplies "where it should go
    # next". Harmless here only because eef_pose is a pass-through key used as
    # the REL_XYZ_ROT6D reference frame and is never embedded into the model.
    "eef_pose": {"start": 0, "end": 6, "original_key": "action"},
}

SONATA_ACTION_GROUPS: dict[str, dict[str, Any]] = {
    "eef_pose": {"start": 0, "end": 6},
}

# HKBU (OpenH Ultravision). Unlike SonATA, the current pose is genuine and lives
# in `observation.state` (xyz + quaternion, 7 wide), while `action` holds the
# absolute next-frame pose (action[t] == state[t+1]). So there is NO state leak:
# state.eef_pose points at observation.state, action.eef_pose at `action`. Both
# are 7-wide because the rotation is a quaternion (the embodiment's ActionConfig
# is registered with input/reference rotation format "quat"). No joint_angles,
# no force_torque -- HKBU ships neither.
HKBU_STATE_GROUPS: dict[str, dict[str, Any]] = {
    "eef_pose": {"start": 0, "end": 7, "original_key": "observation.state"},
}

HKBU_ACTION_GROUPS: dict[str, dict[str, Any]] = {
    "eef_pose": {"start": 0, "end": 7},
}

# HKBU with derived proprioception. `pose_delta` is the per-step probe motion
# written by derived_state.add_state_delta -- past motion only, so it cannot see
# the action target, but it is the momentum signal `copy_last` exploits, which
# is why enabling it also promotes copy_last from a privileged baseline to an
# equal-footing one. `eef_pose` stays a pass-through (REL reference, never
# embedded), so no per-key dropout is needed to keep it out of the model.
HKBU_STATE_GROUPS_WITH_DELTA: dict[str, dict[str, Any]] = {
    **HKBU_STATE_GROUPS,
    "pose_delta": {"start": 0, "end": 6, "original_key": "observation.state_delta"},
}

# SonATA with derived proprioception, for when add_state_delta has been run on
# it too. force_torque is already a real column there; joint_angles is
# deliberately NOT embedded (seven joint angles determine the end-effector pose
# through forward kinematics, which reintroduces the leak).
SONATA_STATE_GROUPS_WITH_DELTA: dict[str, dict[str, Any]] = {
    **SONATA_STATE_GROUPS,
    "pose_delta": {"start": 0, "end": 6, "original_key": "observation.state_delta"},
}

# The UR rig (rig.py). Its `observation.state` is a 7-vector TCP pose, not joint
# angles -- the rig publishes no joint states at all -- so the SonATA defaults do
# not apply. `force_torque` is a real measured column here (the bags' tcp_wrench),
# unlike HKBU which has none. Kept as a named constant so a rebuilt rig dataset
# reproduces the layout `configs/profiles/rig18` was trained under, instead of
# depending on a hand-edited file.
RIG_STATE_GROUPS: dict[str, dict[str, Any]] = {
    "eef_pose": {"start": 0, "end": 7, "original_key": "observation.state"},
    "pose_delta": {"start": 0, "end": 6, "original_key": "observation.state_delta"},
    "force_torque": {"start": 0, "end": 6,
                     "original_key": "observation.meta.force_torque"},
}

RIG_ACTION_GROUPS: dict[str, dict[str, Any]] = {
    "eef_pose": {"start": 0, "end": 7},
}

# Only these reach the model, and only via episodes.jsonl.
SUPPORTED_LANGUAGE_KEYS = ("task", "sub_task")

# What an annotation group *would* map, if the loader consumed one.
ANNOTATION_GROUPS: dict[str, dict[str, Any]] = {
    "text": {"original_key": "instruction.text"},
    "task": {"original_key": "instruction.task"},
    "sub_task": {"original_key": "instruction.sub_task"},
}


def build_modality_json(
    streams: Sequence[str] = ("tpv_camera", "wrist_camera", "ultrasound"),
    *,
    include_annotation_group: bool = False,
    state_groups: dict[str, dict[str, Any]] | None = None,
    action_groups: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """The modality.json contents.

    Defaults to SonATA's mapping. Pass `state_groups`/`action_groups`
    (e.g. `HKBU_STATE_GROUPS`/`HKBU_ACTION_GROUPS`) for another dataset whose
    columns or widths differ.

    Args:
        streams: short stream names. Each maps to `observation.images.<name>`,
            which is both the parquet feature key and the on-disk video
            directory name.
        include_annotation_group: write an `annotation` block. Inert with
            GR00T-H d8369db -- see the module docstring. Default off.
    """
    assert streams, "at least one video stream is required"
    doc: dict[str, Any] = {
        "video": {
            name: {"original_key": f"{VIDEO_KEY_PREFIX}{name}"} for name in streams
        },
        "state": dict(state_groups if state_groups is not None else SONATA_STATE_GROUPS),
        "action": dict(action_groups if action_groups is not None else SONATA_ACTION_GROUPS),
    }
    if include_annotation_group:
        doc["annotation"] = dict(ANNOTATION_GROUPS)
        logger.warning(
            "writing an 'annotation' group. GR00T-H d8369db does not read one: "
            "language reaches the model through episodes.jsonl via the 'task' "
            "or 'sub_task' language key. This block is documentation only."
        )
    return doc


def write_modality_json(
    dataset_root: str | Path,
    streams: Sequence[str] = ("tpv_camera", "wrist_camera", "ultrasound"),
    *,
    include_annotation_group: bool = False,
    overwrite: bool = False,
    state_groups: dict[str, dict[str, Any]] | None = None,
    action_groups: dict[str, dict[str, Any]] | None = None,
) -> Path:
    """Write `<dataset_root>/meta/modality.json`.

    `open_h/prepare_datasets.sh` does the same copy as its first step. Use this
    when you want the streams to come from our config rather than from NVIDIA's
    file, or when you are preparing a dataset written by `writer.py`.
    """
    dataset_root = Path(dataset_root)
    meta = dataset_root / "meta"
    assert meta.exists(), f"no meta/ directory under {dataset_root}"

    path = meta / "modality.json"
    kw = dict(include_annotation_group=include_annotation_group,
              state_groups=state_groups, action_groups=action_groups)
    if path.exists() and not overwrite:
        existing = json.loads(path.read_text())
        new = build_modality_json(streams, **kw)
        if existing == new:
            logger.info("modality.json already matches, leaving it alone")
            return path
        raise FileExistsError(
            f"{path} exists and differs from what we would write. Pass "
            f"overwrite=True if that is intended. Differences:\n"
            + _diff(existing, new)
        )

    doc = build_modality_json(streams, **kw)
    path.write_text(json.dumps(doc, indent=2) + "\n")
    logger.info("wrote %s", path)
    return path


def verify_modality_json(dataset_root: str | Path) -> dict[str, Any]:
    """Check an on-disk modality.json against the parquet schema and info.json.

    Asserts, rather than warns, that:
      - every video group's `original_key` is a real feature,
      - every state/action group's `original_key` column exists,
      - every slice is inside its column's declared width.

    A group whose column is missing is only a printed warning inside GR00T-H's
    loader (`_extract_joint_groups` prints "Warning: Joint group not found" and
    carries on), so the resulting tensor is silently short. This is where that
    turns into a crash instead.
    """
    dataset_root = Path(dataset_root)
    info = json.loads((dataset_root / "meta" / "info.json").read_text())
    modality_path = dataset_root / "meta" / "modality.json"
    assert modality_path.exists(), f"missing {modality_path}"
    modality = json.loads(modality_path.read_text())

    features = info["features"]
    problems: list[str] = []
    checked: dict[str, Any] = {}

    for group, entry in modality.get("video", {}).items():
        key = entry.get("original_key", f"{VIDEO_KEY_PREFIX}{group}")
        if key not in features:
            problems.append(f"video.{group}: no feature {key!r}")
        else:
            checked[f"video.{group}"] = key

    defaults = {"state": "observation.state", "action": "action"}
    for modality_type, default_key in defaults.items():
        for group, entry in modality.get(modality_type, {}).items():
            key = entry.get("original_key", default_key)
            if key not in features:
                problems.append(f"{modality_type}.{group}: no column {key!r}")
                continue
            shape = features[key].get("shape") or []
            width = int(shape[0]) if shape else None
            end = entry.get("end")
            if width is not None and end is not None and int(end) > width:
                problems.append(
                    f"{modality_type}.{group}: slice [{entry.get('start')}:{end}] "
                    f"exceeds {key!r} width {width}"
                )
            checked[f"{modality_type}.{group}"] = f"{key}[{entry.get('start')}:{end}]"

    assert not problems, "modality.json does not match this dataset:\n  " + "\n  ".join(problems)

    if "annotation" in modality:
        logger.warning(
            "modality.json has an 'annotation' group. GR00T-H does not read "
            "one; language comes from episodes.jsonl."
        )

    return {"path": str(modality_path), "resolved": checked}


# --------------------------------------------------------------------------
# Making `sub_task` usable as a language key
# --------------------------------------------------------------------------


def add_sub_task_annotations(
    dataset_root: str | Path,
    *,
    column: str = "instruction.sub_task",
    dry_run: bool = True,
) -> dict[str, Any]:
    """Add a `sub_tasks` list to every entry in `meta/episodes.jsonl`.

    Enables `language: ModalityConfig(modality_keys=["sub_task"])`, which the
    loader expects to find as a list of `{"start", "end", "text"}` spans per
    episode. SonATA carries the text per frame in the parquet instead, so this
    reads that column and compresses it into contiguous runs.

    In every SonATA episode inspected the sub-task is constant, which yields
    exactly one span covering the episode. The run-length encoding is here so
    that an episode with several sub-tasks -- ours will have them -- does not
    need a different code path.

    Args:
        dry_run: report what would change without writing. Default True,
            because this rewrites dataset metadata in place.
    """
    dataset_root = Path(dataset_root)
    episodes_path = dataset_root / "meta" / "episodes.jsonl"
    assert episodes_path.exists(), f"missing {episodes_path}"

    import pyarrow.parquet as pq_mod

    info = json.loads((dataset_root / "meta" / "info.json").read_text())
    chunks_size = int(info.get("chunks_size", 1000))
    data_template = info["data_path"]

    entries = [
        json.loads(line) for line in episodes_path.read_text().splitlines() if line.strip()
    ]
    assert entries, f"{episodes_path} is empty"

    n_updated = 0
    n_missing = 0
    n_spans_total = 0

    for entry in entries:
        ep = int(entry["episode_index"])
        parquet = dataset_root / data_template.format(
            episode_chunk=ep // chunks_size, episode_index=ep
        )
        if not parquet.exists():
            n_missing += 1
            continue
        schema = pq_mod.read_schema(parquet)
        if column not in schema.names:
            n_missing += 1
            continue

        values = pq_mod.read_table(parquet, columns=[column]).column(column).to_pylist()
        spans = _run_length_spans(["" if v is None else str(v) for v in values])
        entry["sub_tasks"] = spans
        n_spans_total += len(spans)
        n_updated += 1

    report = {
        "episodes": len(entries),
        "updated": n_updated,
        "skipped_missing_column_or_parquet": n_missing,
        "mean_spans_per_episode": n_spans_total / n_updated if n_updated else 0.0,
        "dry_run": dry_run,
        "path": str(episodes_path),
    }

    assert n_updated > 0, (
        f"no episode had a {column!r} column. Refusing to rewrite "
        f"{episodes_path} with nothing in it."
    )

    if not dry_run:
        backup = episodes_path.with_suffix(".jsonl.bak")
        if not backup.exists():
            backup.write_text(episodes_path.read_text())
            report["backup"] = str(backup)
        episodes_path.write_text(
            "".join(json.dumps(e) + "\n" for e in entries)
        )
        logger.info("rewrote %s with sub_tasks spans", episodes_path)

    return report


def _run_length_spans(values: Sequence[str]) -> list[dict[str, Any]]:
    """Contiguous runs of equal text as {start, end, text}.

    `end` is exclusive, matching how the loader slices:
    `for i in range(start_idx - horizon, end_idx)`.
    """
    spans: list[dict[str, Any]] = []
    if not values:
        return spans
    start = 0
    for i in range(1, len(values) + 1):
        if i == len(values) or values[i] != values[start]:
            if values[start]:
                spans.append({"start": start, "end": i, "text": values[start]})
            start = i
    return spans


def _diff(a: dict, b: dict) -> str:
    keys = sorted(set(a) | set(b))
    lines = []
    for k in keys:
        if a.get(k) != b.get(k):
            lines.append(f"  {k}: on disk {a.get(k)!r} -> would write {b.get(k)!r}")
    return "\n".join(lines) or "  (top-level keys equal, nested values differ)"
