"""Chunk step k must be the pose at t+k, through GR00T-H's own loader.

The one-step shift found on 2026-12-07 (AUDIT_REPORT.md, section D) survived
every earlier check because `OracleChunk` returns the eval target unchanged and
`decode_roundtrip` starts from that same target. Neither reads the parquet
through GR00T-H's loader, which is where the shift happens: the loader returns
action ROWS `t + delta`, and on us_teleop data `action[t] == state[t+1]`.

So the load-bearing test here writes a small LeRobot episode with a known
trajectory, reads it with GR00T-H's real `LeRobotEpisodeLoader` and
`extract_step_data` under our real `build_modality_config`, converts with the
real `StateActionProcessor`, and requires the result to equal the eval's ground
truth (`actions.to_relative_chunk`) exactly.

Tiers:
  1  pure logic (indices, detection, refusal, config validation): runs anywhere
  2  GR00T-H's loader and processor on a synthetic episode: needs gr00t, no GPU
  3  the real datasets on the SSD agree with what the profiles must say: needs_data
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from sonata_groot import action_alignment as AL
from sonata_groot import actions as A
from sonata_groot import embodiment as Emb

HORIZON = 8
N_FRAMES = 40


# --------------------------------------------------------------------------
# A synthetic us_teleop-style episode
# --------------------------------------------------------------------------


def _states(n: int = N_FRAMES) -> np.ndarray:
    """(n, 7) xyz + quat xyzw. Every step moves a different, non-constant amount,
    so a one-row shift is never confused with the true target."""
    t = np.arange(n, dtype=np.float64)
    xyz = np.stack([4e-4 * t + 1e-5 * t**2, -3e-4 * t, 2e-4 * np.sin(t / 3.0)], 1)
    xyz += np.array([0.45, -0.2, 0.05])
    rv = np.stack([0.002 * t, -0.001 * t, 0.0015 * np.cos(t / 5.0)], 1)
    quat = Rotation.from_rotvec(rv).as_quat()
    return np.concatenate([xyz, quat], 1).astype(np.float32)


def _write_dataset(root: Path, alignment: str, n: int = N_FRAMES) -> np.ndarray:
    """A one-episode LeRobot v2.1 dataset in the us_teleop schema. Returns the states."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    state = _states(n)
    if alignment == "next_pose":
        action = np.roll(state, -1, axis=0)
        action[-1] = state[-1]                       # us_teleop.py:203-204
    else:
        action = state.copy()

    (root / "data" / "chunk-000").mkdir(parents=True)
    (root / "meta").mkdir()
    table = pa.table({
        "episode_index": pa.array([0] * n, pa.int32()),
        "frame_index": pa.array(list(range(n)), pa.int32()),
        "index": pa.array(list(range(n)), pa.int64()),
        "timestamp": pa.array((np.arange(n) / 15.0).tolist(), pa.float64()),
        "task_index": pa.array([0] * n, pa.int32()),
        "observation.state": pa.array([r.tolist() for r in state]),
        "action": pa.array([r.tolist() for r in action]),
        "observation.state_delta": pa.array([[0.0] * 6 for _ in range(n)]),
        "observation.meta.force_torque": pa.array([[0.0] * 6 for _ in range(n)]),
    })
    pq.write_table(table, root / "data" / "chunk-000" / "episode_000000.parquet")

    names = ["x", "y", "z", "qx", "qy", "qz", "qw"]
    info = {
        "codebase_version": "v2.1", "fps": 15.0, "chunks_size": 1000, "total_chunks": 1,
        "total_episodes": 1, "total_frames": n, "splits": {"train": "0:0"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/episode_{episode_index:06d}/{video_key}.mp4",
        "features": {
            "observation.state": {"dtype": "float32", "shape": [7], "names": names},
            "action": {"dtype": "float32", "shape": [7], "names": names},
        },
    }
    (root / "meta" / "info.json").write_text(json.dumps(info))
    (root / "meta" / "episodes.jsonl").write_text(
        json.dumps({"episode_index": 0, "tasks": ["Scan vein 2 with the ultrasound probe."],
                    "length": n}) + "\n")
    (root / "meta" / "tasks.jsonl").write_text(
        json.dumps({"task_index": 0, "task": "Scan vein 2 with the ultrasound probe."}) + "\n")
    # The exact layout of the real us_teleop datasets (modality.RIG_*_GROUPS).
    modality = {
        "video": {},
        "state": {
            "eef_pose": {"start": 0, "end": 7, "original_key": "observation.state"},
            "pose_delta": {"start": 0, "end": 6, "original_key": "observation.state_delta"},
            "force_torque": {"start": 0, "end": 6,
                             "original_key": "observation.meta.force_torque"},
        },
        "action": {"eef_pose": {"start": 0, "end": 7}},
    }
    (root / "meta" / "modality.json").write_text(json.dumps(modality))
    return state


def _euler_poses(state: np.ndarray) -> np.ndarray:
    """(n, 6) xyz + Euler, the form `actions.to_relative_chunk` takes."""
    out = np.empty((len(state), A.POSE_DIM))
    out[:, 0:3] = state[:, 0:3]
    out[:, 3:6] = Rotation.from_quat(state[:, 3:7]).as_euler(A.EULER_SEQ)
    return out


def _embodiment(alignment: str) -> Emb.EmbodimentConfig:
    """The us_teleop arm-B profile, with only the alignment varied."""
    return Emb.EmbodimentConfig(
        tag="NEW_EMBODIMENT",
        state_dropout_prob=0.0,
        state_keys_when_not_masked=["force_torque", "pose_delta"],
        proprioceptive_state_keys=["force_torque", "pose_delta"],
        streams=["wrist_camera", "ultrasound"],
        rotation_format="quat",
        action_horizon=HORIZON,
        action_alignment=alignment,
    )


# --------------------------------------------------------------------------
# Tier 1 -- pure logic
# --------------------------------------------------------------------------


def test_delta_indices_point_at_t_plus_1_to_t_plus_h():
    assert AL.action_delta_indices("current_pose", 4) == [1, 2, 3, 4]
    assert AL.action_delta_indices("next_pose", 4) == [0, 1, 2, 3]
    for alignment in AL.ALIGNMENTS:
        assert AL.horizon_of(AL.action_delta_indices(alignment, 16)) == 16


def test_unknown_alignment_is_refused():
    with pytest.raises(AssertionError, match="action_alignment"):
        AL.action_delta_indices("next", 4)


def test_default_keeps_every_recorded_run_meaning():
    """Profiles written before the fix have no field; they must still mean 1..H."""
    assert Emb.EmbodimentConfig().action_alignment == "current_pose"


@pytest.mark.parametrize("alignment", AL.ALIGNMENTS)
def test_detect_alignment_reads_the_parquet(tmp_path, alignment):
    _write_dataset(tmp_path, alignment)
    assert AL.detect_alignment(tmp_path) == alignment


def test_detect_alignment_returns_none_for_neither(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    _write_dataset(tmp_path, "next_pose")
    f = tmp_path / "data" / "chunk-000" / "episode_000000.parquet"
    t = pq.read_table(f).to_pandas()
    shifted = np.roll(np.stack(t["observation.state"].to_numpy()), -2, axis=0)
    t["action"] = [r.tolist() for r in shifted]          # two rows ahead: neither
    pq.write_table(pa.Table.from_pandas(t, preserve_index=False), f)
    assert AL.detect_alignment(tmp_path) is None


def test_check_alignment_refuses_the_pre_fix_setting_on_next_pose_data(tmp_path):
    """The exact configuration every us_teleop run used until 2026-12-07."""
    _write_dataset(tmp_path, "next_pose")
    with pytest.raises(AssertionError, match="action_alignment: next_pose"):
        AL.check_alignment("current_pose", tmp_path)
    assert AL.check_alignment("next_pose", tmp_path) == "next_pose"


def test_sonata_layout_on_next_pose_data_is_refused_with_the_real_fix(tmp_path):
    """Found in the 2026-12-07 dummy run: with no modality.json, run_train.py wrote the TUM
    SonATA layout, whose reference pose is the action column itself. Comparing a column with
    itself says 'current_pose', so the old message advised the wrong fix."""
    _write_dataset(tmp_path, "next_pose")
    m = json.loads((tmp_path / "meta" / "modality.json").read_text())
    m["state"]["eef_pose"] = {"start": 0, "end": 7, "original_key": "action"}
    (tmp_path / "meta" / "modality.json").write_text(json.dumps(m))
    assert AL.detect_alignment(tmp_path) == "current_pose"      # the trap
    assert AL.raw_alignment(tmp_path) == "next_pose"            # the truth
    for alignment in AL.ALIGNMENTS:
        with pytest.raises(AssertionError, match="TUM SonATA layout"):
            AL.check_alignment(alignment, tmp_path)


def test_raw_alignment_ignores_a_dataset_without_a_pose_state(tmp_path):
    _write_dataset(tmp_path, "next_pose")
    info = json.loads((tmp_path / "meta" / "info.json").read_text())
    info["features"]["observation.state"]["names"] = [f"j{i}" for i in range(7)]  # joint angles
    (tmp_path / "meta" / "info.json").write_text(json.dumps(info))
    assert AL.raw_alignment(tmp_path) is None


def test_embodiment_yaml_rejects_an_unknown_alignment(tmp_path):
    p = tmp_path / "embodiment.yaml"
    p.write_text("tag: NEW_EMBODIMENT\naction_alignment: next\n")
    with pytest.raises(AssertionError, match="action_alignment"):
        Emb.load_embodiment_config(p)


# --------------------------------------------------------------------------
# Tier 2 -- GR00T-H's real loader and processor. No GPU, no weights.
# --------------------------------------------------------------------------


def _loader_chunks(root: Path, alignment: str):
    """(modality_config, [(t, state rows, action rows)]) via GR00T-H's own loader."""
    pytest.importorskip("gr00t")
    from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
    from gr00t.data.dataset.sharded_single_step_dataset import extract_step_data

    mc = Emb.build_modality_config(_embodiment(alignment))
    mc = {k: v for k, v in mc.items() if k != "video"}       # no videos in the fixture
    loader = LeRobotEpisodeLoader(root, mc, skip_video=True, require_stats=False)
    df = loader[0]
    deltas = mc["action"].delta_indices
    out = []
    for t in range(len(df) - max(deltas)):
        step = extract_step_data(df, t, mc, "new_embodiment")
        out.append((t, step.states["eef_pose"], step.actions["eef_pose"]))
    return mc, out


def test_modality_config_uses_alignment():
    pytest.importorskip("gr00t")
    nxt = Emb.build_modality_config(_embodiment("next_pose"))["action"].delta_indices
    cur = Emb.build_modality_config(_embodiment("current_pose"))["action"].delta_indices
    assert nxt == list(range(0, HORIZON))
    assert cur == list(range(1, HORIZON + 1))


def test_loader_chunk_is_the_eval_target_with_next_pose(tmp_path):
    """The fix: through GR00T-H's loader, chunk step k is state[t+k], k = 1..H."""
    state = _write_dataset(tmp_path, "next_pose")
    _, chunks = _loader_chunks(tmp_path, "next_pose")
    # Every reference index the eval scores ("drop": t + H must exist) is trained on.
    assert {t for t, _, _ in chunks} >= set(range(N_FRAMES - HORIZON))
    for t, ref, act in chunks:
        np.testing.assert_array_equal(ref[0], state[t])
        if t + HORIZON < N_FRAMES:
            np.testing.assert_array_equal(act, state[t + 1: t + 1 + HORIZON])


def test_loader_chunk_was_one_step_ahead_before_the_fix(tmp_path):
    """The bug, pinned: the pre-fix setting on next_pose data reads state[t+2..t+H+1]."""
    state = _write_dataset(tmp_path, "next_pose")
    _, chunks = _loader_chunks(tmp_path, "current_pose")
    t, _, act = chunks[0]
    np.testing.assert_array_equal(act, state[t + 2: t + 2 + HORIZON])
    assert np.abs(act - state[t + 1: t + 1 + HORIZON]).max() > 1e-4


def test_current_pose_data_still_uses_one_to_h(tmp_path):
    """SonATA-style data (action column = pose at t) is unchanged by the fix."""
    state = _write_dataset(tmp_path, "current_pose")
    _, chunks = _loader_chunks(tmp_path, "current_pose")
    for t, ref, act in chunks:
        np.testing.assert_array_equal(ref[0], state[t])
        np.testing.assert_array_equal(act, state[t + 1: t + 1 + HORIZON])


def test_processor_relative_chunk_equals_eval_ground_truth(tmp_path):
    """End to end: loader -> StateActionProcessor.apply_action (REL_XYZ_ROT6D,
    identity statistics) must give exactly `actions.to_relative_chunk`, the
    target `run_eval` scores against."""
    from sonata_groot import decode_roundtrip as RT

    state = _write_dataset(tmp_path, "next_pose")
    mc, chunks = _loader_chunks(tmp_path, "next_pose")
    stats = {
        "action": {"eef_pose": {"mean": np.zeros((HORIZON, 3)).tolist(),
                                "std": np.ones((HORIZON, 3)).tolist()}},
        "state": {k: {"mean": [0.0] * d, "std": [1.0] * d, "min": [-1.0] * d,
                      "max": [1.0] * d, "q01": [-1.0] * d, "q99": [1.0] * d}
                  for k, d in (("eef_pose", 7), ("pose_delta", 6), ("force_torque", 6))},
    }
    proc = RT.build_state_action_processor(
        stats, {k: v for k, v in mc.items() if k in ("state", "action")}, "new_embodiment")
    euler = _euler_poses(state.astype(np.float64))
    checked = 0
    for t, ref, act in chunks:
        if t + HORIZON >= N_FRAMES:
            continue
        rel = proc.apply_action({"eef_pose": act}, "new_embodiment",
                                state={"eef_pose": ref})["eef_pose"]
        expected = A.to_relative_chunk(euler, t, HORIZON)
        np.testing.assert_allclose(np.asarray(rel)[:, :3], expected[:, :3], atol=1e-6)
        np.testing.assert_allclose(np.asarray(rel)[:, 3:9], expected[:, 3:9], atol=1e-5)
        checked += 1
    assert checked == N_FRAMES - HORIZON


# --------------------------------------------------------------------------
# Tier 3 -- the real datasets (workstation, SSD mounted)
# --------------------------------------------------------------------------

LEROBOT = Path(os.environ.get("US_LEROBOT_ROOT",
                              Path(__file__).resolve().parents[2] / "data" / "lerobot"))


@pytest.mark.needs_data
@pytest.mark.parametrize("subset", ["us_teleop_v12", "us_teleop_prelim", "us_teleop_bif",
                                    "us_teleop_bif_lang", "us_teleop_v3_heldout"])
def test_real_us_teleop_datasets_are_next_pose(subset):
    root = LEROBOT / subset
    if not (root / "meta" / "modality.json").exists():
        pytest.skip(f"{root} not on disk (set US_LEROBOT_ROOT)")
    assert AL.detect_alignment(root) == "next_pose"
