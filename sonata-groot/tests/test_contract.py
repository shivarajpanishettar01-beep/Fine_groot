"""The frozen Project 1 -> Project 2 contract and checkpoint manifest.

Pins that the spec constants stay consistent with actions.py (a drift here would
silently mislead Project 2) and that the manifest bundles weight hashes plus the
specs.
"""

from __future__ import annotations

import json

from sonata_groot import actions as A
from sonata_groot import contract as C


def test_action_spec_matches_actions_constants():
    assert C.ACTION_SPEC["native_dim"] == A.RELATIVE_DIM == 9
    assert C.ACTION_SPEC["horizon"] == A.DEFAULT_HORIZON == 50
    assert C.ACTION_SPEC["output_dim"] == A.POSE_DIM == 6
    assert C.ACTION_SPEC["horizon_seconds"] == A.horizon_seconds()


def test_observation_spec_streams_and_masking():
    v = C.OBSERVATION_SPEC["video"]
    assert v["streams"] == ["tpv_camera", "wrist_camera", "ultrasound"]
    assert v["order_matters"] is True
    assert C.OBSERVATION_SPEC["state"]["masked_at_inference"] is True
    assert C.OBSERVATION_SPEC["state"]["state_dropout_prob"] == 1.0


def test_sha256_is_deterministic(tmp_path):
    f = tmp_path / "w.safetensors"
    f.write_bytes(b"weights-bytes")
    assert C.sha256_of(f) == C.sha256_of(f)


def test_manifest_bundles_hashes_and_specs(tmp_path):
    ckpt = tmp_path / "checkpoint-20000"
    ckpt.mkdir()
    (ckpt / "model.safetensors").write_bytes(b"abc")
    (ckpt / "model-2.safetensors").write_bytes(b"def")

    manifest = C.build_checkpoint_manifest(
        ckpt,
        provenance={"gr00t_h_commit": "d8369db"},
        eval_metrics={"trans_mae_mm": 9.4},
        dataset_identity={"total_episodes": 2397},
    )
    assert set(manifest["weight_files"]) == {"model.safetensors", "model-2.safetensors"}
    assert len(manifest["weight_sha256"]) == 2
    assert manifest["observation_spec"]["video"]["streams"][0] == "tpv_camera"
    assert manifest["action_spec"]["native_representation"] == "REL_XYZ_ROT6D"
    assert manifest["provenance"]["gr00t_h_commit"] == "d8369db"
    assert manifest["eval_metrics"]["trans_mae_mm"] == 9.4
    # Round-trips as JSON.
    json.dumps(manifest)


def test_action_spec_pins_translation_unit_and_its_enforcement():
    """Metres is a promise this repo keeps, not a property of the checkpoint.

    A checkpoint emits its training parquet's unit, and that is not uniform
    across this study (HKBU is native millimetres). If the spec ever stops
    naming the mechanism that converts, Project 2 has no way to know it must
    supply pose_unit_scale, and the failure is a silent 1000x robot command.
    """
    assert C.ACTION_SPEC["translation_units"] == "metres"
    enforcement = C.ACTION_SPEC["translation_unit_enforcement"]
    assert "pose_unit_scale" in enforcement
    assert "0.001" in enforcement and "1.0" in enforcement


def test_shipped_dataset_configs_declare_the_scale_that_reaches_metres():
    """Each dataset's pose_unit_scale must map its NATIVE unit onto metres.

    Pinned per config rather than inferred, so changing one is a deliberate act
    and not a silent regression: TUM and the rig record metres already, HKBU
    records millimetres (hkbu.py keeps it native on disk).
    """
    from pathlib import Path

    from sonata_groot.dataset import load_dataset_config

    expected = {
        "configs/dataset.yaml": 1.0,                       # TUM, native metres
        "configs/dataset_hkbu.yaml": 0.001,                # HKBU, native mm
        "configs/dataset_rig.yaml": 1.0,                   # UR rig, native metres
        "configs/profiles/hkbu/dataset.yaml": 0.001,
        "configs/profiles/hkbu_state/dataset.yaml": 0.001,
        "configs/profiles/rig/dataset.yaml": 1.0,
        "configs/profiles/tum_usonly/dataset.yaml": 1.0,
        "configs/profiles/tum_usonly_state/dataset.yaml": 1.0,
    }
    root = Path(__file__).resolve().parents[1]
    for rel, want in expected.items():
        path = root / rel
        if not path.exists():          # profiles are optional in a trimmed tree
            continue
        got = float(load_dataset_config(path).pose_unit_scale)
        assert got == want, f"{rel}: pose_unit_scale {got}, expected {want}"
