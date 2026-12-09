"""Embodiment registration against GR00T-H.

Nothing here imports gr00t at module scope. Every function that needs it
imports inside its own body, so this module loads on a laptop.

What was checked in the GR00T-H source (commit d8369db) rather than assumed:

- `EmbodimentTag.TUM_SONATA_FRANKA` exists (`gr00t/data/embodiment_tags.py`),
  and a full modality config for it ships at
  `open_h/embodiments/tum_sonata_franka/tum_sonata_franka_config.py`. Importing
  `open_h.embodiments` auto-registers it, along with every other Open-H
  embodiment.
- `EMBODIMENT_TAG_TO_PROJECTOR_INDEX` in
  `gr00t/model/gr00t_n1d7/processing_gr00t_n1d7.py` maps
  `"tum_sonata_franka" -> 7`. So a projector slot is reserved.
- The released checkpoint's recipe, `open_h/gr00t_h_config.yaml`, trains on 14
  embodiments and SonATA is **not** one of them. The slot exists; the weights
  in it are very likely at initialisation. Zero-shot is a documented floor, not
  a prediction.
- `register_modality_config` asserts the tag is not already registered, so
  re-registering the auto-registered SonATA config raises. Overriding it means
  writing into `MODALITY_CONFIGS` deliberately, which `register_config` below
  does with a loud log rather than a silent replacement.

TODO(workstation): confirm on the real checkpoint. `checkpoint_report()` reads
`embodiment_id.json` from the checkpoint and tells you whether the tag is
present, and `projector_is_trained()` inspects the weights.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


SONATA_TAG = "TUM_SONATA_FRANKA"
SONATA_TAG_VALUE = "tum_sonata_franka"
NEW_EMBODIMENT_TAG = "NEW_EMBODIMENT"

# From gr00t/model/gr00t_n1d7/processing_gr00t_n1d7.py.
KNOWN_PROJECTOR_INDICES = {"tum_sonata_franka": 7, "new_embodiment": 10}

# From open_h/gr00t_h_config.yaml -- the recipe that produced the release.
CHECKPOINT_TRAINING_MIX = (
    "cmr_versius", "jhu_imerse_dvrk", "jhu_imerse_dvrk_mono",
    "jhu_lscr_dvrk_smarts", "stanford_dvrk_real", "obuda_dvrk",
    "rob_surgical_bitrack", "jhu_imerse_star_il", "ustc_torin_tuodao",
    "hamlyn_dvrk_30hz", "ucsd_dvrk", "ucb_dvrk", "turin_mitic_ex_vivo",
    "tud_tundra_ur5e",
)


@dataclass
class EmbodimentConfig:
    """Mirror of configs/embodiment.yaml."""

    tag: str = SONATA_TAG
    base_model: str = "nvidia/GR00T-H-N1.7"
    state_dropout_prob: float = 1.0
    state_keys_when_not_masked: list[str] = field(
        default_factory=lambda: ["force_torque"]
    )
    streams: list[str] = field(
        default_factory=lambda: ["tpv_camera", "wrist_camera", "ultrasound"]
    )
    action_horizon: int = 16
    # What the dataset's `action` column holds at row t: "current_pose" (TUM
    # SonATA, action delta_indices 1..H) or "next_pose" (action[t] == state[t+1]:
    # HKBU, rig, us_teleop, usann exports; delta_indices 0..H-1). Either way
    # chunk step k is the pose at t+k, which is what the eval scores. See
    # sonata_groot.action_alignment; run_train.py checks it against the parquet.
    action_alignment: str = "current_pose"
    language_key: str = "task"
    # Pose rotation encoding in the dataset. SonATA stores Euler; HKBU and our
    # own writer store a quaternion. Threaded into the ActionConfig so the
    # REL_XYZ_ROT6D conversion reads the right input/reference rotation format.
    rotation_format: str = "euler"
    # Proprioceptive state keys the dataset actually carries and that would be
    # embedded when state is not masked. SonATA has joint angles + force/torque;
    # HKBU has neither, so set this to [] for HKBU.
    proprioceptive_state_keys: list[str] = field(
        default_factory=lambda: ["joint_angles", "force_torque"]
    )
    # How many ultrasound frames the model sees, ending at the current one.
    # 1 (the default, and what every run before 2026-09-11 used) means the
    # policy decides from a single frame, which makes "stationary" and "about
    # to move" the same input -- the `holding` failure measured on all three
    # datasets in docs/REPORT_USONLY.md.
    #
    # T frames become video delta_indices [-(T-1) .. 0]. The processor stacks
    # them to (T, C, H, W) and flattens views to (T*V, C, H, W), so cost in
    # vision tokens, activations and video decoding scales LINEARLY with T.
    #
    # REQUIRES train.yaml `allow_padding: true` when > 1. Valid step indices
    # are computed from the ACTION horizon only
    # (sharded_single_step_dataset.py:396), so step 0 still requests index
    # -(T-1); without padding that negative index wraps to the END of the
    # episode and trains on silently wrong frames. `_validate` enforces this.
    image_history: int = 1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def vision_only(self) -> bool:
        return self.state_dropout_prob >= 1.0


def load_embodiment_config(path: str | Path | None = None) -> EmbodimentConfig:
    import yaml

    if path is None:
        path = Path(__file__).resolve().parents[2] / "configs" / "embodiment.yaml"
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"embodiment config not found: {path}")
    raw = yaml.safe_load(path.read_text()) or {}
    cfg = EmbodimentConfig(**raw)

    assert cfg.tag in (SONATA_TAG, NEW_EMBODIMENT_TAG), (
        f"tag must be {SONATA_TAG} or {NEW_EMBODIMENT_TAG}, got {cfg.tag!r}. "
        f"Any other Open-H tag would apply another robot's column mapping to "
        f"SonATA parquet."
    )
    from .action_alignment import ALIGNMENTS

    assert cfg.action_alignment in ALIGNMENTS, (
        f"action_alignment must be one of {ALIGNMENTS}, got {cfg.action_alignment!r}"
    )
    assert int(cfg.image_history) >= 1, (
        f"image_history must be >= 1, got {cfg.image_history}"
    )
    assert 0.0 <= cfg.state_dropout_prob <= 1.0, (
        f"state_dropout_prob must be in [0, 1], got {cfg.state_dropout_prob}"
    )
    if not cfg.vision_only:
        assert "joint_angles" not in cfg.state_keys_when_not_masked, (
            "joint angles determine end-effector pose through forward "
            "kinematics, which reintroduces the state leak this study exists "
            "to avoid. Prefer zeros, or force_torque alone."
        )
    # The state group must embed at least one key, masked or not. It feeds
    # ModalityConfig.modality_keys; the processor then drops the `eef_pose`
    # pass-through and concatenates what is left. An empty remainder reaches
    # `torch.cat([])`, which raises "expected a non-empty list of Tensors"
    # inside a DataLoader worker minutes into a run -- far from its cause.
    # Vision-only is expressed by state_dropout_prob = 1.0 zeroing the tensor,
    # never by removing it.
    embedded = (
        cfg.proprioceptive_state_keys if cfg.vision_only else cfg.state_keys_when_not_masked
    )
    assert embedded, (
        f"embodiment {cfg.tag!r} embeds no state keys "
        f"({'proprioceptive_state_keys' if cfg.vision_only else 'state_keys_when_not_masked'} "
        f"is empty), so the state tensor would be empty and training dies in a "
        f"DataLoader worker at processing_gr00t_n1d7.py torch.cat(). List at "
        f"least one key; with state_dropout_prob = 1.0 it is zeroed anyway and "
        f"the run stays vision-only."
    )
    return cfg


# --------------------------------------------------------------------------
# GR00T-H interaction. Everything below imports gr00t lazily.
# --------------------------------------------------------------------------


def import_open_h() -> None:
    """Import GR00T-H and auto-register every Open-H embodiment config.

    `open_h/embodiments/__init__.py` discovers and executes every `*_config.py`
    on import, which is what puts TUM_SONATA_FRANKA into MODALITY_CONFIGS.
    """
    import open_h.embodiments  # noqa: F401


def resolve_tag(tag: str):
    """str -> EmbodimentTag, using GR00T-H's own case-insensitive resolver."""
    from gr00t.data.embodiment_tags import EmbodimentTag

    return EmbodimentTag.resolve(tag)


def registered_config(tag: str) -> dict:
    """The ModalityConfig dict GR00T-H currently has registered for `tag`."""
    import_open_h()
    from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS

    value = resolve_tag(tag).value
    assert value in MODALITY_CONFIGS, (
        f"embodiment {tag!r} has no registered modality config. Registered: "
        f"{sorted(MODALITY_CONFIGS)}"
    )
    return MODALITY_CONFIGS[value]


def build_modality_config(cfg: EmbodimentConfig) -> dict:
    """Our modality config: NVIDIA's SonATA config with our horizon.

    Structure copied from `tum_sonata_franka_config.py`, not re-derived:

      video      the three streams, delta_indices [0]
      state      joint_angles + force_torque embedded, eef_pose pass-through
      action     eef_pose, REL_XYZ_ROT6D, Euler in, xyz+rot6d out,
                 delta_indices 1..H (current_pose) or 0..H-1 (next_pose),
                 temporal_meanstd normalisation
      language   `task`, resolved from episodes.jsonl -> tasks.jsonl

    Two deliberate departures:

    1. `action_horizon` comes from our config. NVIDIA ships 50; three 480x640
       streams on one 48 GB GPU do not fit that at a useful batch size.
    2. The state group is left intact even though this is a vision-only study.
       `eef_pose` is a pass-through key that is never embedded, and the
       REL_XYZ_ROT6D conversion needs it as the reference frame. Proprioception
       is removed by `state_dropout_prob = 1.0` instead, which is the mechanism
       GR00T-H's own recipe uses for every surgical embodiment, and which
       replaces the encoded state features with a learned mask token.
    """
    from gr00t.data.types import (
        ActionConfig,
        ActionFormat,
        ActionRepresentation,
        ActionType,
        ModalityConfig,
    )

    from .action_alignment import action_delta_indices

    horizon = int(cfg.action_horizon)
    assert horizon >= 1, f"action_horizon must be >= 1, got {horizon}"
    assert cfg.rotation_format in ("euler", "quat"), (
        f"rotation_format must be 'euler' or 'quat', got {cfg.rotation_format!r}"
    )

    if cfg.vision_only:
        embedded_state = list(cfg.proprioceptive_state_keys)
    else:
        embedded_state = list(cfg.state_keys_when_not_masked)

    state_keys = embedded_state + ["eef_pose"]

    return {
        "video": ModalityConfig(
            # [0] for the default T=1; [-3,-2,-1,0] for T=4. The dataset clamps
            # negative indices to frame 0 at the start of an episode, but ONLY
            # when allow_padding is on -- see EmbodimentConfig.image_history.
            delta_indices=list(range(-(int(cfg.image_history) - 1), 1)),
            modality_keys=list(cfg.streams),
        ),
        "state": ModalityConfig(
            delta_indices=[0],
            modality_keys=state_keys,
            mean_std_embedding_keys=embedded_state,
            # Loaded for the REL_XYZ_ROT6D reference, never sent to the model.
            pass_through_keys=["eef_pose"],
        ),
        "action": ModalityConfig(
            # Chunk step k must be the pose at t+k. Which action ROW holds it
            # depends on the dataset schema -- see action_alignment.
            delta_indices=action_delta_indices(cfg.action_alignment, horizon),
            modality_keys=["eef_pose"],
            action_configs=[
                ActionConfig(
                    rep=ActionRepresentation.REL_XYZ_ROT6D,
                    type=ActionType.EEF,
                    format=ActionFormat.XYZ_ROT6D,
                    state_key="eef_pose",
                    normalization_type="temporal_meanstd",
                    input_rotation_format=cfg.rotation_format,
                    reference_rotation_format=cfg.rotation_format,
                )
            ],
        ),
        "language": ModalityConfig(
            delta_indices=[0],
            modality_keys=[cfg.language_key],
        ),
    }


def register_config(cfg: EmbodimentConfig, *, force: bool = True) -> str:
    """Put our modality config into GR00T-H's registry. Returns the tag value.

    `register_modality_config` asserts the tag is unregistered, and importing
    `open_h.embodiments` has already registered TUM_SONATA_FRANKA. Overriding
    it is therefore a direct write into MODALITY_CONFIGS, done here so that it
    happens in exactly one place and says so in the log.

    Set force=False to keep NVIDIA's config verbatim -- which also means
    NVIDIA's horizon of 50.
    """
    import_open_h()
    from gr00t.configs.data.embodiment_configs import (
        MODALITY_CONFIGS,
        register_modality_config,
    )

    tag = resolve_tag(cfg.tag)
    value = tag.value

    if value not in MODALITY_CONFIGS:
        register_modality_config(build_modality_config(cfg), embodiment_tag=tag)
        logger.info("registered modality config for %s", value)
        return value

    if not force:
        existing = MODALITY_CONFIGS[value]
        existing_horizon = len(existing["action"].delta_indices)
        logger.info(
            "keeping NVIDIA's registered config for %s (horizon %d); "
            "configs/embodiment.yaml:action_horizon=%d is ignored",
            value, existing_horizon, cfg.action_horizon,
        )
        return value

    MODALITY_CONFIGS[value] = build_modality_config(cfg)
    logger.warning(
        "OVERRIDING the pre-registered %s modality config with ours "
        "(horizon %d, streams %s). This is deliberate; see "
        "embodiment.build_modality_config.",
        value, cfg.action_horizon, cfg.streams,
    )
    return value


# --------------------------------------------------------------------------
# Checkpoint introspection
# --------------------------------------------------------------------------


def checkpoint_report(base_model: str) -> dict[str, Any]:
    """What a checkpoint knows about our embodiment.

    Reads `embodiment_id.json`, which `processing_gr00t_n1d7.py` writes beside
    the model and reloads as `embodiment_id_mapping`. A tag missing from that
    file means the checkpoint has no projector slot for it at all.

    Works on a local directory or an HF repo id.
    """
    mapping = _load_embodiment_id_mapping(base_model)
    report: dict[str, Any] = {
        "base_model": base_model,
        "embodiment_id_json_found": mapping is not None,
        "n_embodiments": len(mapping) if mapping else 0,
        "sonata_tag_present": bool(mapping and SONATA_TAG_VALUE in mapping),
        "sonata_projector_index": (mapping or {}).get(SONATA_TAG_VALUE),
        "expected_projector_index": KNOWN_PROJECTOR_INDICES[SONATA_TAG_VALUE],
        "in_release_training_mix": SONATA_TAG_VALUE in CHECKPOINT_TRAINING_MIX,
    }
    report["verdict"] = _verdict(report)
    return report


def _load_embodiment_id_mapping(base_model: str) -> dict[str, int] | None:
    local = Path(base_model) / "embodiment_id.json"
    if local.exists():
        return json.loads(local.read_text())
    try:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(base_model, "embodiment_id.json")
        return json.loads(Path(path).read_text())
    except Exception as exc:  # noqa: BLE001 -- reported, not swallowed
        logger.warning(
            "could not read embodiment_id.json from %s: %s", base_model, exc
        )
        return None


def _verdict(report: dict[str, Any]) -> str:
    if not report["embodiment_id_json_found"]:
        return (
            "embodiment_id.json unavailable -- cannot tell whether this "
            "checkpoint has a SonATA projector. Fine-tune before believing any "
            "number."
        )
    if not report["sonata_tag_present"]:
        return (
            f"this checkpoint has no {SONATA_TAG_VALUE!r} projector. Use "
            f"tag: NEW_EMBODIMENT in configs/embodiment.yaml."
        )
    if not report["in_release_training_mix"]:
        return (
            f"projector slot {report['sonata_projector_index']} exists, but "
            f"SonATA is absent from the released training mix in "
            f"open_h/gr00t_h_config.yaml. Treat zero-shot output as an "
            f"untrained floor, not a prediction."
        )
    return "checkpoint was trained on this embodiment."


def projector_is_trained(base_model: str, tag: str = SONATA_TAG) -> dict[str, Any]:
    """Heuristic: does the embodiment projector for `tag` look trained?

    Compares the projector row for this embodiment against the others in the
    same tensor. A slot that was reserved but never trained typically retains
    its initialisation and stands out -- usually a much smaller or a suspiciously
    uniform weight norm.

    This is evidence, not proof. Report the numbers; do not branch on them.

    TODO(workstation): the exact parameter name for the per-embodiment
    projector could not be confirmed from the laptop. This walks the state dict
    for tensors whose leading dimension equals `max_num_embodiments` (32 by
    default) and reports every candidate, so it degrades to "here is what I
    found" rather than to a wrong answer.
    """
    import torch  # noqa: PLC0415 -- GPU import stays inside the function
    from safetensors.torch import load_file

    index = KNOWN_PROJECTOR_INDICES.get(resolve_tag(tag).value)
    if index is None:
        return {"error": f"no known projector index for {tag}"}

    shards = sorted(Path(base_model).glob("*.safetensors"))
    if not shards:
        return {
            "error": (
                f"no .safetensors under {base_model}. Download the checkpoint "
                f"locally first; this check does not stream from the hub."
            )
        }

    candidates: dict[str, Any] = {}
    for shard in shards:
        for name, tensor in load_file(str(shard)).items():
            if tensor.ndim >= 2 and tensor.shape[0] >= index + 1 and tensor.shape[0] <= 64:
                norms = torch.linalg.vector_norm(
                    tensor.reshape(tensor.shape[0], -1).float(), dim=1
                )
                candidates[name] = {
                    "shape": list(tensor.shape),
                    "norm_this_embodiment": float(norms[index]),
                    "norm_median_others": float(
                        torch.median(torch.cat([norms[:index], norms[index + 1:]]))
                    ),
                }
    return {
        "tag": resolve_tag(tag).value,
        "projector_index": index,
        "candidates": candidates,
        "note": (
            "a norm far below the median of the other rows means the slot was "
            "reserved but never trained"
        ),
    }
