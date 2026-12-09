"""Standalone GR00T-H policy: a checkpoint you can call with raw arrays.

`evaluate.GrootPredictor` can only run against a prepared LeRobot dataset -- it
needs `LeRobotEpisodeLoader` to fetch a frame by episode and index. That is right
for offline evaluation and useless for deployment, where the observation arrives
from a camera and a robot rather than from parquet.

This module is the other half, and the thing Project 2 actually imports:

    policy = GrootHPolicy.from_configs("checkpoints/best/...", "configs/embodiment_rig.yaml")
    action = policy.predict(Observation(
        images={"ultrasound": frame},          # (H, W, 3) uint8 RGB
        state={"eef_pose": pose7, "force_torque": wrench6, "pose_delta": vel6},
        instruction="Scan the vascular phantom with the ultrasound probe.",
    ))                                          # -> (horizon, 6) absolute xyz+Euler

No dataset, no parquet, no episode index. The observation is validated against
the checkpoint's own registered modality config, so a contract violation (a
missing stream, a wrong state width, an empty instruction) fails at the boundary
with a message naming the offender -- instead of becoming a confidently wrong
action on a real robot.

The two pure pieces -- assembling GR00T-H's observation dict and decoding its
action chunk -- live here as free functions and are unit-tested without a GPU.
`GrootPredictor` uses the same decoder, so offline evaluation and live inference
cannot drift apart in how they read the model's output.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
from pathlib import Path
import time
from typing import Any, Sequence

import numpy as np

from . import actions as A


logger = logging.getLogger(__name__)


@dataclass
class Observation:
    """One timestep, as the robot sees it.

    Attributes:
        images: short stream name -> (H, W, 3) uint8 RGB. Keys must match the
            checkpoint's registered video modality keys (e.g. "ultrasound").
        state: state key -> 1-D float array. Must cover the checkpoint's state
            modality keys. `eef_pose` is required: it is the REL_XYZ_ROT6D
            reference frame even when state is masked.
        instruction: the task string. Empty is rejected -- a language-conditioned
            policy given no language is a silent behaviour change, not a default.
    """

    images: dict[str, np.ndarray]
    state: dict[str, np.ndarray] = field(default_factory=dict)
    instruction: str = ""

    def validate(
        self,
        *,
        video_keys: Sequence[str],
        state_keys: Sequence[str],
        image_hw: tuple[int, int] | None = None,
    ) -> None:
        """Check this observation against the checkpoint's contract. Raises."""
        missing = [k for k in video_keys if k not in self.images]
        assert not missing, (
            f"observation is missing video stream(s) {missing}; the checkpoint "
            f"expects {list(video_keys)} and got {sorted(self.images)}"
        )
        for key in video_keys:
            img = np.asarray(self.images[key])
            assert img.ndim == 3 and img.shape[2] == 3, (
                f"image {key!r} must be (H, W, 3) RGB, got {img.shape}"
            )
            assert img.dtype == np.uint8, (
                f"image {key!r} must be uint8 (0-255), got {img.dtype}. A float "
                f"image here is silently rescaled by the processor."
            )
            if image_hw is not None and img.shape[:2] != tuple(image_hw):
                logger.warning(
                    "image %r is %s, the training data was %s; the processor "
                    "will resize, but a different aspect ratio is a domain shift",
                    key, img.shape[:2], tuple(image_hw),
                )

        missing_state = [k for k in state_keys if k not in self.state]
        assert not missing_state, (
            f"observation is missing state key(s) {missing_state}; the "
            f"checkpoint expects {list(state_keys)} and got {sorted(self.state)}"
        )
        for key in state_keys:
            arr = np.asarray(self.state[key])
            assert arr.ndim == 1 and arr.size > 0, (
                f"state {key!r} must be a non-empty 1-D vector, got {arr.shape}"
            )
            assert np.all(np.isfinite(arr)), f"state {key!r} has non-finite values"

        assert self.instruction and self.instruction.strip(), (
            "instruction is empty. This policy is language-conditioned; pass the "
            "task string the checkpoint was trained with."
        )


# --------------------------------------------------------------------------
# Pure conversions -- unit-tested without a GPU
# --------------------------------------------------------------------------


def build_observation_dict(
    obs: Observation,
    *,
    video_keys: Sequence[str],
    state_keys: Sequence[str],
    language_keys: Sequence[str],
) -> dict[str, Any]:
    """Observation -> the nested dict `Gr00tPolicy.get_action` expects.

    Video must arrive as `(B, T, H, W, C)` -- five dimensions. `Gr00tPolicy`
    asserts on this. The offline path feeds `extract_step_data` output, which is
    already `(T, H, W, C)`, so one leading batch axis is enough there; a live
    `Observation` holds a single `(H, W, C)` frame at t and needs BOTH the time
    and batch axes. Adding only one dim produced a 4-D array and an assertion
    from inside get_action, which meant `predict()` -- the method that commands
    the robot -- failed on every live observation while the offline evaluator
    was unaffected. Accept either layout and normalise, so the live and offline
    paths cannot diverge again.

    OBSERVATION_SPEC pins `observation_timesteps: 1` -- no history window
    reaches the model -- so T is 1 for a single frame.
    """
    video: dict[str, Any] = {}
    for key in video_keys:
        frame = np.asarray(obs.images[key])
        if frame.ndim == 3:                  # (H, W, C) -> (T=1, H, W, C)
            frame = frame[None, ...]
        assert frame.ndim == 4, (
            f"video key {key!r} must be (H, W, C) or (T, H, W, C), got "
            f"{frame.shape}"
        )
        video[key] = frame[None, ...]        # -> (B=1, T, H, W, C)

    out: dict[str, Any] = {
        "video": video,
        "language": {k: [[obs.instruction]] for k in language_keys},
    }
    if state_keys:
        # (B, T, D) and float32 -- check_observation asserts both exactly. The
        # offline path never hit either: extract_step_data already returns
        # float32 with a time axis.
        state: dict[str, Any] = {}
        for key in state_keys:
            vec = np.asarray(obs.state[key], dtype=np.float32)
            if vec.ndim == 1:                # (D,) -> (T=1, D)
                vec = vec[None, :]
            assert vec.ndim == 2, (
                f"state key {key!r} must be (D,) or (T, D), got {vec.shape}"
            )
            state[key] = vec[None, ...]      # -> (B=1, T, D)
        out["state"] = state
    return out


def extract_action_chunk(
    action_chunk: dict[str, Any], key: str, horizon: int
) -> np.ndarray:
    """Model output -> (horizon, 6) absolute xyz + Euler poses, or a loud failure.

    `StateActionProcessor.unapply_action` denormalises and converts
    REL_XYZ_ROT6D back to absolute, so what arrives is the dataset's own pose
    layout: 6 wide for Euler datasets, 7 for quaternion ones. Both are returned
    as xyz+Euler, which is what ACTION_SPEC promises Project 2.

    A width of 9 means the relative representation was never converted back --
    an embodiment misconfiguration, not something to reshape around.
    """
    raw = action_chunk.get(key)
    assert raw is not None, (
        f"policy returned keys {sorted(action_chunk)}, expected {key!r}"
    )
    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    assert arr.ndim == 2 and arr.shape[0] == horizon, (
        f"policy returned {arr.shape}, expected ({horizon}, 6)"
    )
    if arr.shape[1] == A.POSE_DIM:
        return arr
    if arr.shape[1] == A.POSE_DIM_QUAT:
        return A.quat_pose_to_euler_pose(arr)
    raise AssertionError(
        f"policy returned {arr.shape[1]} action dimensions. Expected "
        f"{A.POSE_DIM} (xyz+euler) or {A.POSE_DIM_QUAT} (xyz+quat). A width of 9 "
        f"means the REL_XYZ_ROT6D output was not converted back to absolute -- "
        f"check the ActionConfig on the registered embodiment."
    )


def seed_sampler(seed: int | None, *, call_key: Any = 0, draw: int = 0) -> None:
    """Make one diffusion draw reproducible, without making K draws identical.

    The action head is a diffusion model sampling from torch's global RNG, which
    nothing seeds. Two evaluations of the SAME weights on the SAME data
    therefore disagree -- measured at roughly 0.5% on HKBU val, which is large
    enough to hide a real improvement from a denoising-step or horizon change.

    The seed mixes three things: the run's base seed, a key identifying WHICH
    observation this is, and the index of the draw within that observation. The
    draw index is what keeps averaged samples independent -- seeding every draw
    alike would return K copies of one trajectory and average to nothing. The
    call key is what makes a subset evaluation agree with the full run on the
    chunks they share, instead of merely being self-consistent: pass something
    stable like (episode_index, t), not a counter, wherever one exists.

    No-op when `seed` is None, which stays the default: sampling is stochastic
    unless a caller asks otherwise.
    """
    if seed is None:
        return
    import torch

    mixed = (int(seed) * 1_000_003 + hash(call_key) * 31 + int(draw)) % (2**31 - 1)
    torch.manual_seed(mixed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(mixed)


# --------------------------------------------------------------------------
# The policy
# --------------------------------------------------------------------------


class GrootHPolicy:
    """A loaded GR00T-H checkpoint, callable on raw observations.

    All torch/gr00t imports happen in `__init__`, so importing this module costs
    nothing on a machine without the GPU stack.

    `pose_unit_scale` is what makes `predict()` honour ACTION_SPEC's declared
    metres, and it is not optional bookkeeping. A checkpoint emits translations
    in whatever unit its training parquet used, which is not the same across
    this study's datasets: TUM is native metres (scale 1.0), HKBU is native
    millimetres (scale 0.001, converted mm->m only in this repo's reader -- see
    hkbu.py). Leave it at 1.0 for a TUM- or rig-trained checkpoint; pass
    `dataset_cfg.pose_unit_scale` for one trained on HKBU. Getting it wrong is a
    silent 1000x, and it is a robot command -- the offline evaluator had exactly
    this bug and it read as a diverged model rather than a unit error.
    """

    def __init__(
        self,
        model_path: str | Path,
        embodiment_cfg: Any,
        *,
        device: str = "cuda:0",
        denoising_steps: int | None = None,
        pose_unit_scale: float = 1.0,
        action_samples: int = 1,
        seed: int | None = None,
    ):
        from gr00t.policy.gr00t_policy import Gr00tPolicy

        from .embodiment import register_config

        self.model_path = str(model_path)
        self.cfg = embodiment_cfg
        self.tag_value = register_config(embodiment_cfg)
        self.policy = Gr00tPolicy(
            embodiment_tag=self.tag_value, model_path=self.model_path, device=device
        )
        if denoising_steps is not None:
            self.policy.model.config.num_inference_timesteps = int(denoising_steps)
        self.denoising_steps = denoising_steps
        self.pose_unit_scale = float(pose_unit_scale)
        assert self.pose_unit_scale > 0, (
            f"pose_unit_scale must be positive, got {pose_unit_scale}"
        )
        self.action_samples = int(action_samples)
        assert self.action_samples >= 1, (
            f"action_samples must be >= 1, got {action_samples}"
        )
        self.seed = seed
        self._call_index = 0
        self.modality_configs = self.policy.modality_configs
        self._latencies: list[float] = []

        assert self.horizon == int(embodiment_cfg.action_horizon), (
            f"checkpoint predicts {self.horizon} steps but the embodiment config "
            f"says {embodiment_cfg.action_horizon}. They must agree, and "
            f"temporal_stats.json must have been generated at that horizon."
        )

    @classmethod
    def from_configs(
        cls,
        model_path: str | Path,
        embodiment_config: str | Path,
        dataset_config: str | Path | None = None,
        **kwargs: Any,
    ) -> "GrootHPolicy":
        """Load from a checkpoint directory and an embodiment YAML.

        Pass `dataset_config` -- the dataset.yaml the checkpoint was TRAINED
        under -- and `pose_unit_scale` is read from it instead of being
        remembered by hand. Without it the scale defaults to 1.0, which is
        correct for TUM and the rig and silently wrong by 1000x for HKBU, so
        prefer the config over the default whenever one exists.
        """
        from .embodiment import load_embodiment_config

        if dataset_config is not None and "pose_unit_scale" not in kwargs:
            from .dataset import load_dataset_config

            kwargs["pose_unit_scale"] = float(
                load_dataset_config(dataset_config).pose_unit_scale
            )
        return cls(model_path, load_embodiment_config(embodiment_config), **kwargs)

    # -- the contract this checkpoint actually expects ---------------------

    @property
    def video_keys(self) -> list[str]:
        return list(self.modality_configs["video"].modality_keys)

    @property
    def state_keys(self) -> list[str]:
        state = self.modality_configs.get("state")
        return list(state.modality_keys) if state is not None else []

    @property
    def language_keys(self) -> list[str]:
        return list(self.modality_configs["language"].modality_keys)

    @property
    def horizon(self) -> int:
        # len, not max: next_pose checkpoints use delta_indices 0..H-1.
        return len(self.modality_configs["action"].delta_indices)

    @property
    def action_key(self) -> str:
        return self.modality_configs["action"].modality_keys[0]

    def contract(self) -> dict[str, Any]:
        """What to feed this checkpoint. Print it before wiring a robot to it."""
        return {
            "model_path": self.model_path,
            "embodiment_tag": self.tag_value,
            "video_keys": self.video_keys,
            "state_keys": self.state_keys,
            "language_keys": self.language_keys,
            "horizon": self.horizon,
            "denoising_steps": self.denoising_steps,
            "action_samples": self.action_samples,
            "seed": self.seed,
            "pose_unit_scale": self.pose_unit_scale,
            "returns": "(horizon, 6) absolute xyz + extrinsic-xyz Euler, "
                       "metres and radians, in the robot base frame",
            "units_note": (
                f"the checkpoint emits translations in its training unit; "
                f"predict() multiplies those by pose_unit_scale="
                f"{self.pose_unit_scale} to reach the metres promised above. "
                f"1.0 means the checkpoint was already metric (TUM, rig); "
                f"0.001 converts a millimetre-native checkpoint (HKBU)."
            ),
        }

    # -- inference ---------------------------------------------------------

    def predict(self, obs: Observation, *, validate: bool = True) -> np.ndarray:
        """One observation -> (horizon, 6) absolute xyz+Euler poses."""
        if validate:
            obs.validate(video_keys=self.video_keys, state_keys=self.state_keys)
        payload = build_observation_dict(
            obs, video_keys=self.video_keys, state_keys=self.state_keys,
            language_keys=self.language_keys,
        )
        # One timed block around ALL draws: what the robot waits for is the
        # whole prediction, not one sample of it. K draws cost K forwards.
        start = time.perf_counter()
        draws = []
        for k in range(self.action_samples):
            seed_sampler(self.seed, call_key=self._call_index, draw=k)
            action_chunk, _ = self.policy.get_action(payload)
            draws.append(
                extract_action_chunk(action_chunk, self.action_key, self.horizon)
            )
        self._latencies.append(time.perf_counter() - start)
        self._call_index += 1
        absolute = A.average_pose_chunks(draws) if len(draws) > 1 else draws[0]

        # Into ACTION_SPEC's declared metres. Translation only; rotation is
        # unitless. See the class docstring for why this is not a no-op.
        if self.pose_unit_scale != 1.0:
            absolute = absolute.copy()
            absolute[:, 0:3] *= self.pose_unit_scale
        return absolute

    def predict_guarded(
        self,
        obs: Observation,
        *,
        limits: Any = None,
        allow_retract: bool = False,
        **kwargs: Any,
    ) -> tuple[np.ndarray, Any]:
        """`predict`, with the action envelope applied. Use THIS to drive an arm.

        Returns `(poses, envelope_result)`. `poses` is (horizon, 6) absolute
        xyz+Euler exactly as `predict` returns; `envelope_result` says whether
        anything was clamped or halted and why. **Log the result** -- a silent
        clamp is a policy failure you did not notice.

        Why this exists, measured on `rig18v2-usonly/checkpoint-2000` over 831
        held-out chunks: 4.6% of predictions command more than 5 mm of travel
        along the probe's contact axis while the probe moves less than 1 mm,
        reaching 28 mm against a true 0.24 mm. 86% recur at a different sampler
        seed, so averaging more draws does not remove them. Replaying those
        predictions through this envelope bounded 38 of 38, and on the 48 other
        chunks it touched it moved z CLOSER to the truth in 48 of 48.

        `predict` is deliberately left unguarded: adding a silent clamp to it
        would change the meaning of every offline number this project has
        measured. The guard is opt-in and explicit.

        Contact force is read from `obs.state["force_torque"]` when present. If
        it is absent -- a vision-only checkpoint need not declare it as a state
        key, though the rig still publishes it -- the probe is assumed to be IN
        CONTACT, which is the conservative branch: the z caps stay engaged.
        Pass `allow_retract=True` to authorise a deliberate lift-off; that is a
        supervisor decision and must never be driven by the policy's own output.
        """
        from . import safety as S  # local: keeps safety optional for offline use

        absolute = self.predict(obs, **kwargs)

        ref = obs.state.get("eef_pose")
        assert ref is not None and len(ref) >= 3, (
            "predict_guarded needs obs.state['eef_pose'] as the reference frame. "
            "It is required even when state is masked -- the policy predicts "
            "displacement, and turning that into a pose command needs to know "
            "where the probe currently is."
        )
        ref_xyz = np.asarray(ref, dtype=np.float64)[:3]

        ft = obs.state.get("force_torque")
        force_n = (float(np.linalg.norm(np.asarray(ft, dtype=np.float64)[:3]))
                   if ft is not None and len(ft) >= 3 else float("inf"))
        if not np.isfinite(force_n):
            force_n = 0.0 if allow_retract else S.EnvelopeLimits().contact_release_n

        rel_mm = (absolute[:, 0:3] - ref_xyz[None, :]) * S.M_TO_MM
        res = S.apply_envelope(rel_mm, force_n=force_n, limits=limits,
                               allow_retract=allow_retract,
                               z_now_m=float(ref_xyz[2]))
        guarded = absolute.copy()
        guarded[:, 0:3] = ref_xyz[None, :] + res.chunk_mm / S.M_TO_MM
        if res.halted:
            # A halt means command nothing: hold the current pose for the chunk.
            guarded[:, 0:3] = ref_xyz[None, :]
        return guarded, res

    def predict_relative(
        self, obs: Observation, reference_pose: np.ndarray, **kwargs: Any
    ) -> np.ndarray:
        """(horizon, 9) reference-relative chunk -- the space metrics live in.

        Use this to score a live prediction with the same `metrics` functions the
        offline tables use; use `predict` to command a robot.
        """
        absolute = self.predict(obs, **kwargs)
        return A.relative_to(np.asarray(reference_pose, dtype=np.float64), absolute)

    def latency_summary(self) -> dict[str, Any]:
        """Inference latency in milliseconds. Check it against your cycle time."""
        if not self._latencies:
            return {"n": 0}
        ms = np.asarray(self._latencies) * 1000.0
        return {
            "n": int(ms.size),
            "denoising_steps": self.denoising_steps,
            "action_samples": self.action_samples,
            "mean_ms": float(ms.mean()),
            "median_ms": float(np.median(ms)),
            "p95_ms": float(np.percentile(ms, 95)),
            "max_ms": float(ms.max()),
        }
