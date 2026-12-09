"""Derived proprioceptive state (probe velocity) and the state-enabled configs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from sonata_groot import actions as A
from sonata_groot import derived_state as D

pytest.importorskip("pandas", reason="needs parquet")
pytest.importorskip("pyarrow", reason="needs parquet")

import pyarrow.parquet as pq

from sonata_groot import hkbu as H
from _hkbu_fixture import _write_case


# --------------------------------------------------------------------------
# The maths
# --------------------------------------------------------------------------


def test_pose_delta_translation_and_rotation():
    poses = np.zeros((4, 6))
    poses[:, 0] = [0, 1, 3, 6]          # dx = 0, 1, 2, 3
    poses[:, 5] = [0, 0.1, 0.2, 0.3]    # constant yaw rate
    d = D.pose_delta(poses)
    np.testing.assert_allclose(d[:, 0], [0, 1, 2, 3], atol=1e-9)
    np.testing.assert_allclose(d[:, 5], [0, 0.1, 0.1, 0.1], atol=1e-9)


def test_pose_delta_row_zero_is_zero_and_quat_matches_euler():
    rng = np.random.default_rng(7)
    poses = np.concatenate(
        [np.cumsum(rng.normal(0, 1e-3, (10, 3)), axis=0),
         np.cumsum(rng.normal(0, 1e-3, (10, 3)), axis=0)], axis=1
    )
    d = D.pose_delta(poses)
    assert np.allclose(d[0], 0.0)
    quat = A.euler_pose_to_quat_pose(poses)
    np.testing.assert_allclose(D.pose_delta(quat), d, atol=1e-9)


def test_pose_delta_is_past_only():
    """delta[t] must depend on t-1 and t, never on t+1."""
    poses = np.zeros((5, 6))
    poses[:, 0] = [0.0, 1.0, 2.0, 3.0, 99.0]   # perturb only the LAST frame
    d_full = D.pose_delta(poses)
    poses2 = poses.copy()
    poses2[4, 0] = -50.0                        # change the future
    d2 = D.pose_delta(poses2)
    np.testing.assert_allclose(d_full[:4], d2[:4], atol=1e-12)


# --------------------------------------------------------------------------
# Writing the column
# --------------------------------------------------------------------------


@pytest.fixture
def hkbu_dataset(tmp_path, rng):
    src = tmp_path / "ultravision_lab"
    _write_case(src, "caseA", 3, rng)
    _write_case(src, "caseB", 3, rng)
    out = tmp_path / "hkbu_all"
    H.consolidate(src, out)
    return out


def test_dry_run_writes_nothing(hkbu_dataset):
    rep = D.add_state_delta(hkbu_dataset, pose_source_column="observation.state")
    assert rep["dry_run"] is True and rep["episodes"] > 0
    t = pq.read_table(hkbu_dataset / "data" / "chunk-000" / "episode_000000.parquet")
    assert D.STATE_DELTA_COLUMN not in t.column_names
    info = json.loads((hkbu_dataset / "meta" / "info.json").read_text())
    assert D.STATE_DELTA_COLUMN not in info["features"]


def test_apply_adds_column_and_feature(hkbu_dataset):
    rep = D.add_state_delta(hkbu_dataset, pose_source_column="observation.state",
                            apply=True)
    assert rep["episodes"] == 6
    t = pq.read_table(hkbu_dataset / "data" / "chunk-000" / "episode_000000.parquet")
    assert D.STATE_DELTA_COLUMN in t.column_names
    delta = np.stack(t.column(D.STATE_DELTA_COLUMN).to_pylist())
    state = np.stack(t.column("observation.state").to_pylist())
    assert delta.shape[1] == D.STATE_DELTA_WIDTH
    np.testing.assert_allclose(delta, D.pose_delta(state), atol=1e-9)

    info = json.loads((hkbu_dataset / "meta" / "info.json").read_text())
    assert info["features"][D.STATE_DELTA_COLUMN]["shape"] == [6]


def test_apply_is_idempotent(hkbu_dataset):
    D.add_state_delta(hkbu_dataset, pose_source_column="observation.state", apply=True)
    first = pq.read_table(
        hkbu_dataset / "data" / "chunk-000" / "episode_000000.parquet"
    ).column(D.STATE_DELTA_COLUMN).to_pylist()
    D.add_state_delta(hkbu_dataset, pose_source_column="observation.state", apply=True)
    second = pq.read_table(
        hkbu_dataset / "data" / "chunk-000" / "episode_000000.parquet"
    ).column(D.STATE_DELTA_COLUMN).to_pylist()
    assert first == second


def test_modality_json_with_delta_resolves(hkbu_dataset):
    from sonata_groot import modality as Mo
    D.add_state_delta(hkbu_dataset, pose_source_column="observation.state", apply=True)
    Mo.write_modality_json(hkbu_dataset, streams=["ultrasound"],
                           state_groups=Mo.HKBU_STATE_GROUPS_WITH_DELTA,
                           action_groups=Mo.HKBU_ACTION_GROUPS, overwrite=True)
    resolved = Mo.verify_modality_json(hkbu_dataset)["resolved"]
    assert resolved["state.pose_delta"] == "observation.state_delta[0:6]"
    assert resolved["state.eef_pose"] == "observation.state[0:7]"


# --------------------------------------------------------------------------
# The state-enabled embodiment configs
# --------------------------------------------------------------------------


@pytest.mark.parametrize("name,expected", [
    ("embodiment_hkbu_state.yaml", ["pose_delta"]),
    ("embodiment_tum_usonly_state.yaml", ["force_torque"]),
])
def test_state_configs_embed_the_right_keys(name, expected):
    from sonata_groot import embodiment as Emb
    path = Path(__file__).resolve().parents[1] / "configs" / name
    if not path.exists():  # HKBU/TUM configs live in archive/configs since 2026-12-07
        pytest.skip(f"{name} is archived")
    cfg = Emb.load_embodiment_config(path)
    assert cfg.vision_only is False, "state must NOT be masked in the state variant"
    assert cfg.state_keys_when_not_masked == expected
    assert "joint_angles" not in cfg.state_keys_when_not_masked  # FK leak
    assert cfg.streams == ["ultrasound"]
