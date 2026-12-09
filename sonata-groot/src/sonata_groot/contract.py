"""The frozen Project 1 -> Project 2 interface: observation and action specs.

Project 2 (live ultrasound + UR7e, closed-loop) reuses the Project 1 checkpoint
without touching the GR00T-H core. For that to be safe, the exact shape of what
the model consumes and produces has to be a fixed, importable contract rather
than prose in a report. This module *is* that contract: Project 2 imports
``OBSERVATION_SPEC`` / ``ACTION_SPEC`` and matches them.

Every value here is taken from the validated configuration
(``configs/embodiment.yaml``, ``configs/dataset.yaml``) and the conventions in
``actions.py`` -- not invented. If the configuration changes, this must change
with it; ``build_checkpoint_manifest`` stamps the live config alongside the spec
so a mismatch is detectable rather than silent.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from . import actions as A


# What GR00T-H receives, per inference step. See docs/PROJECT1_REPORT.md §5.
OBSERVATION_SPEC: dict[str, Any] = {
    "video": {
        "streams": ["tpv_camera", "wrist_camera", "ultrasound"],
        "order_matters": True,
        "note": "order is the order the model receives the views in; must match "
                "the checkpoint's registered embodiment.",
        "resolution_hw": [480, 640],
        "channels": 3,
        "dtype": "uint8",
        "colour": "RGB",
        "model_crop_hw": [224, 392],
        "note_crop": "the model resizes then crops internally to 224x392.",
    },
    "state": {
        "key": "eef_pose",
        "role": "REL_XYZ_ROT6D reference frame (delta_indices=[0])",
        "masked_at_inference": True,
        "state_dropout_prob": 1.0,
        "note": "vision-only: a learned mask token replaces the encoded state. "
                "eef_pose is still required as the reference pose at t; in SonATA "
                "it equals the action column (the state leak), so it is never fed "
                "as a feature. Project 2 supplies the true UR7e EEF pose here.",
    },
    "language": {
        "key": "task",
        "type": "instruction string",
        "note": "one natural-language instruction per step.",
    },
    "temporal": {
        "observation_timesteps": 1,
        "note": "single frame at t; no history window reaches the model.",
    },
    "coordinate_frame": "robot base frame",
    "translation_units": "metres",
    "rotation_units": "radians",
    "euler_convention": "extrinsic xyz (scipy 'xyz')",
}


# What GR00T-H produces. See docs/PROJECT1_REPORT.md §6.
ACTION_SPEC: dict[str, Any] = {
    "native_representation": "REL_XYZ_ROT6D",
    "native_dim": A.RELATIVE_DIM,             # 9 = 3 translation + 6D rotation
    "horizon": A.DEFAULT_HORIZON,             # 50 steps
    "horizon_seconds": A.horizon_seconds(),   # 1.667 s at 30 Hz
    "predicts": "t+1 .. t+H relative to the reference pose at t",
    "post_processing": "StateActionProcessor.unapply_action denormalises and "
                       "converts back to absolute (H, 6) xyz+Euler",
    "output_representation": "absolute xyz + extrinsic-xyz Euler",
    "output_dim": A.POSE_DIM,                 # 6
    "translation_units": "metres",
    "rotation_units": "radians",
    # Metres is a promise this repo has to keep, not a property the checkpoint
    # has. A checkpoint emits translations in whatever unit its training parquet
    # used, and that is NOT uniform here: TUM and the rig are native metres,
    # HKBU is native millimetres (converted mm->m only in this repo's reader --
    # see hkbu.py). `GrootHPolicy.predict()` multiplies translation by
    # `pose_unit_scale` to land in the metres declared above, so an
    # HKBU-trained checkpoint MUST be constructed with pose_unit_scale=0.001.
    # Build the policy with `from_configs(..., dataset_config=<its dataset.yaml>)`
    # and the scale is taken from the config the checkpoint was trained under
    # rather than remembered by hand.
    #
    # This is load-bearing for Project 2: the value is a robot command, and
    # getting it wrong is a silent 1000x, not a crash. The offline evaluator
    # carried exactly this bug against HKBU and it read as a diverged model
    # (13,517x worse than copy_last) rather than as a unit error.
    "translation_unit_enforcement": (
        "GrootHPolicy.predict() applies pose_unit_scale (1.0 for a TUM- or "
        "rig-trained checkpoint, 0.001 for HKBU). Check "
        "GrootHPolicy.contract()['pose_unit_scale'] before commanding hardware."
    ),
    "coordinate_frame": "robot base frame",
    "normalization": "temporal z-score (per-timestep), clipped to [-5, 5]; stats "
                     "in meta/temporal_stats.json (horizon-dependent).",
    "project2_adapter": "convert the absolute (H, 6) chunk into UR7e commands.",
}


def sha256_of(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def weight_files(checkpoint_dir: str | Path) -> list[Path]:
    d = Path(checkpoint_dir)
    return sorted(list(d.glob("*.safetensors")) + list(d.glob("*.bin")))


def build_checkpoint_manifest(
    checkpoint_dir: str | Path,
    *,
    provenance: dict[str, Any] | None = None,
    eval_metrics: dict[str, Any] | None = None,
    dataset_identity: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The manifest that travels with a packaged checkpoint.

    Bundles the frozen observation/action contract, the weight-file hashes (so
    Project 2 loads a known set of bytes), and whatever provenance / eval metrics
    are supplied. This is what makes the checkpoint loadable and trustworthy
    independently of the run that produced it.
    """
    checkpoint_dir = Path(checkpoint_dir)
    weights = weight_files(checkpoint_dir)
    return {
        "checkpoint_dir": str(checkpoint_dir),
        "weight_files": [w.name for w in weights],
        "weight_sha256": {w.name: sha256_of(w) for w in weights},
        "observation_spec": OBSERVATION_SPEC,
        "action_spec": ACTION_SPEC,
        "provenance": provenance or {},
        "eval_metrics": eval_metrics or {},
        "dataset_identity": dataset_identity or {},
        "project2_note": (
            "Reuse without modifying the GR00T-H core: supply OBSERVATION_SPEC "
            "(3 RGB streams in the named order, the eef_pose reference, a task "
            "string), load these weights + meta/temporal_stats.json, and adapt "
            "the ACTION_SPEC absolute (H,6) chunk to UR7e commands."
        ),
    }
