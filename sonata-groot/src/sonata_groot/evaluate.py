"""Chunk comparison and the results tables.

One function drives everything: `run_evaluation` walks the sample generator
once and hands each sample to every predictor, baselines and model alike. That
is deliberate. If baselines were computed in a separate pass they would
eventually be computed over a different set of frames, a different horizon, or
a different chunk-end policy, and the difference would show up as a model
improvement.

What gets reported, and in what order of trust:

1. Differences between rows of the same table. These share the conversion, the
   sample set and the metric, so they are defensible even if the conversion
   itself has a bug.
2. Per-phase and per-horizon-step breakdowns, same argument.
3. Absolute error in mm. Do not headline this. It depends on the conversion
   being right in a way the comparisons do not.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
from pathlib import Path
import time
from typing import Any, Iterable, Sequence

import numpy as np

from . import actions as A
from . import baselines as B
from . import metrics as M
from .dataset import DatasetConfig, EvalSample, SonataDataset
from .results import EpisodeRecorder


logger = logging.getLogger(__name__)

# Methods whose action diagnostics are trivial by construction and so add only
# noise: zero_delta has no magnitude (ratio 0, direction undefined) and oracle
# is exact. copy_last and every learned method keep theirs -- copy_last is the
# bar the magnitude/direction gap is read against.
_DIAGNOSTIC_SKIP = frozenset({"oracle", "zero_delta"})


@dataclass
class EvaluationResult:
    """Everything one evaluation pass produced."""

    split: str
    n_samples: int
    n_episodes: int
    horizon: int
    chunk_end_policy: str
    eval_stride: int
    accumulators: dict[str, M.ChunkMetrics]
    privileged: set[str]
    seconds: float
    # From the dataset's info.json, not actions.FPS. The header and the
    # `ahead/s` column were computed at 30 Hz for every dataset, so HKBU (20 Hz)
    # printed "horizon 16 (0.53 s)" for a chunk that is 0.8 s, and the rig
    # (18 Hz) was labelled the same way. The errors were never wrong; the time
    # labels beside them were.
    fps: float = A.FPS
    # Whether the learned model(s) in this pass received proprioceptive state.
    # Decides which baseline the footnote calls equal-footing: for a
    # vision-only model it is zero_delta; for a `_state` arm the model has the
    # same momentum signal copy_last uses, so copy_last IS the fair comparison
    # and the old footnote -- written for the vision-only arm -- was wrong.
    model_state_visible: bool | None = None

    def table(self, title: str | None = None) -> str:
        rows = [
            (self._label(name), acc.overall.summary())
            for name, acc in self.accumulators.items()
        ]
        header = title or (
            f"{self.split}  |  {self.n_episodes} episodes, {self.n_samples} chunks, "
            f"horizon {self.horizon} ({A.horizon_seconds(self.horizon, self.fps):.2f} s "
            f"at {self.fps:g} Hz), "
            f"chunk-end={self.chunk_end_policy}"
        )
        return M.format_table(rows, header)

    def phase_table(self, phase: str) -> str:
        rows = [
            (
                self._label(name),
                acc.by_phase[phase].summary() if phase in acc.by_phase
                else M.empty_summary(),
            )
            for name, acc in self.accumulators.items()
        ]
        return M.format_table(rows, f"phase: {phase}")

    def phases_present(self) -> list[str]:
        seen: set[str] = set()
        for acc in self.accumulators.values():
            seen.update(acc.by_phase)
        return [p for p in M.PHASES if p in seen] + sorted(seen - set(M.PHASES))

    def _label(self, name: str) -> str:
        return f"{name} *" if name in self.privileged else name

    def report(self, per_step_for: Sequence[str] | None = None) -> str:
        """The full text report: overall, per phase, per horizon step."""
        parts = [self.table(), ""]

        if self.privileged:
            if self.model_state_visible:
                parts.append(
                    "* uses proprioceptive pose history. The model in this pass "
                    "ALSO receives proprioceptive state, so these ARE "
                    "equal-footing comparisons: copy_last is the bar."
                )
            else:
                parts.append(
                    "* uses proprioceptive pose history, which the vision-only "
                    "model does not receive. Not an equal-footing comparison; "
                    "zero_delta is."
                )
            parts.append("")

        for phase in self.phases_present():
            parts.append(self.phase_table(phase))
            parts.append("")

        names = per_step_for or list(self.accumulators)
        for name in names:
            acc = self.accumulators.get(name)
            if acc is None or acc.overall.n == 0:
                continue
            parts.append(f"per horizon step -- {name}")
            parts.append(M.format_per_step(acc.per_step(), fps=self.fps))
            parts.append("")

        # Action diagnostics: the magnitude/direction story the scalar tables
        # hide. Skip the trivial-by-construction baselines (zero_delta has no
        # magnitude, oracle is exact) and report the learned methods plus
        # copy_last, the bar they are judged against.
        for name in names:
            acc = self.accumulators.get(name)
            if acc is None or acc.overall.n == 0 or name in _DIAGNOSTIC_SKIP:
                continue
            parts.append(M.format_diagnostics(acc.diagnostics(), name=name))
            parts.append("")

        return "\n".join(parts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "split": self.split,
            "n_samples": self.n_samples,
            "n_episodes": self.n_episodes,
            "horizon": self.horizon,
            "horizon_seconds": A.horizon_seconds(self.horizon, self.fps),
            "fps": self.fps,
            "model_state_visible": self.model_state_visible,
            "chunk_end_policy": self.chunk_end_policy,
            "eval_stride": self.eval_stride,
            "seconds": self.seconds,
            "privileged": sorted(self.privileged),
            "methods": {
                name: acc.summary() for name, acc in self.accumulators.items()
            },
        }

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2))
        return path


def run_evaluation(
    dataset: SonataDataset,
    predictors: Sequence[B.Predictor],
    *,
    split: str | None = "test",
    episode_indices: Sequence[int] | None = None,
    stride: int | None = None,
    max_samples: int | None = None,
    max_episodes: int | None = None,
    deadband_mm: float = 0.1,
    progress_every: int = 2000,
    recorder: EpisodeRecorder | None = None,
) -> EvaluationResult:
    """Score every predictor over one pass of the sample generator.

    Args:
        dataset: an already-configured SonataDataset.
        predictors: baselines and/or a model wrapper. Order is preserved in the
            printed table.
        split: split name, or None for every filtered episode.
        episode_indices: explicit episode list; overrides `split`. This is how
            the held-out-instruction evaluation reuses the same code path.
        max_samples: stop after this many chunks. For smoke tests only -- it
            biases toward whichever episodes come first.
        recorder: optional per-episode result writer. Receives every sample's
            targets and every method's predictions, so the aggregate table and
            the saved arrays can never come from different passes.

    Returns:
        EvaluationResult. Empty results raise rather than returning a table of
        dashes.
    """
    cfg = dataset.cfg
    assert predictors, "run_evaluation needs at least one predictor"

    names = [p.name for p in predictors]
    assert len(set(names)) == len(names), f"duplicate predictor names: {names}"

    accumulators = {
        p.name: M.ChunkMetrics(cfg.horizon, deadband_mm=deadband_mm)
        for p in predictors
    }
    expected_dim = A.RELATIVE_DIM

    episode_meta: dict[int, dict[str, Any]] = {}
    if recorder is not None:
        episode_meta = {
            record.index: {
                "sub_task": record.sub_task,
                "phantom": record.phantom,
                "instruction": dict(record.instruction),
                "tasks": list(record.tasks),
                "length": record.length,
                "split": record.split,
                "centre_freq_mhz": record.centre_freq_mhz,
                "parquet": str(record.parquet),
                "videos": {
                    stream: str(dataset.video_path(record.index, stream))
                    for stream in dataset.video_keys
                },
            }
            for record in dataset.episodes()
        }

    started = time.time()
    n_samples = 0
    episodes_seen: set[int] = set()

    for sample in dataset.iter_samples(
        split=split,
        episode_indices=episode_indices,
        stride=stride,
        max_episodes=max_episodes,
    ):
        assert sample.target.shape == (cfg.horizon, expected_dim), (
            f"target chunk is {sample.target.shape}, expected "
            f"({cfg.horizon}, {expected_dim})"
        )
        episodes_seen.add(sample.episode_index)

        predictions: dict[str, np.ndarray] = {}
        for predictor in predictors:
            pred = np.asarray(predictor(sample), dtype=np.float64)
            assert pred.shape == sample.target.shape, (
                f"{predictor.name} returned {pred.shape}, target is "
                f"{sample.target.shape}"
            )
            assert np.all(np.isfinite(pred)), (
                f"{predictor.name} returned non-finite values at episode "
                f"{sample.episode_index} step {sample.t}"
            )
            accumulators[predictor.name].update(
                pred, sample.target, phase=sample.phase, sub_task=sample.sub_task
            )
            predictions[predictor.name] = pred

        if recorder is not None:
            recorder.add(
                sample, predictions,
                episode_meta=episode_meta.get(sample.episode_index),
            )

        n_samples += 1
        if progress_every and n_samples % progress_every == 0:
            logger.info("evaluated %d chunks (%d episodes)", n_samples, len(episodes_seen))
        if max_samples is not None and n_samples >= max_samples:
            break

    assert n_samples > 0, (
        f"evaluation produced zero samples for split {split!r}. Refusing to "
        f"emit an empty results table."
    )

    if recorder is not None:
        recorder.close()

    privileged = {n for n in accumulators if n in B.PRIVILEGED_BASELINES}
    # getattr: the unit tests drive this with a stub that has no info.json.
    fps = float((getattr(dataset, "info", None) or {}).get("fps", A.FPS))
    # A learned predictor exposes its embodiment config; state is "visible"
    # when it is not fully dropped out. None when there is no model in the pass.
    visible = [
        float(getattr(p.embodiment_cfg, "state_dropout_prob", 1.0)) < 1.0
        for p in predictors if hasattr(p, "embodiment_cfg")
    ]
    model_state_visible = any(visible) if visible else None
    return EvaluationResult(
        split=split if episode_indices is None else "custom",
        n_samples=n_samples,
        n_episodes=len(episodes_seen),
        horizon=cfg.horizon,
        chunk_end_policy=cfg.chunk_end_policy,
        eval_stride=cfg.eval_stride if stride is None else stride,
        accumulators=accumulators,
        privileged=privileged,
        seconds=time.time() - started,
        fps=fps,
        model_state_visible=model_state_visible,
    )


def evaluate_all_splits(
    dataset: SonataDataset,
    predictors: Sequence[B.Predictor],
    *,
    splits: Iterable[str] = ("test",),
    include_held_out: bool = True,
    output_dir: str | Path | None = None,
    save_arrays: bool = True,
    model_provenance: dict[str, Any] | None = None,
    **kwargs: Any,
) -> dict[str, EvaluationResult]:
    """Standard evaluation: the named splits, plus held-out instructions.

    The held-out-instruction split is the *same* test episodes filtered down to
    those whose instruction template never occurs in training. Same model, same
    conversion, evaluated twice.

    When `output_dir` is given, each split also gets a per-episode result tree
    under `<output_dir>/<split>/` -- see `results.EpisodeRecorder`.
    """
    out: dict[str, EvaluationResult] = {}

    def _recorder(name: str) -> EpisodeRecorder | None:
        if output_dir is None:
            return None
        return EpisodeRecorder(
            Path(output_dir) / name,
            [p.name for p in predictors],
            horizon=dataset.cfg.horizon,
            split=name,
            save_arrays=save_arrays,
            deadband_mm=float(kwargs.get("deadband_mm", 0.1)),
            model_provenance=model_provenance,
            fps=float((getattr(dataset, "info", None) or {}).get("fps", A.FPS)),
        )

    for split in splits:
        out[split] = run_evaluation(
            dataset, predictors, split=split, recorder=_recorder(split), **kwargs
        )

    if include_held_out and dataset.cfg.held_out_instructions.enabled:
        held = dataset.held_out_instruction_episodes()
        if len(held):
            name = "test_held_out_instructions"
            out[name] = run_evaluation(
                dataset, predictors, episode_indices=held,
                recorder=_recorder(name), **kwargs
            )
        else:
            logger.warning(
                "skipping the held-out-instruction split: it is empty. Every "
                "%r value in test also occurs in train.",
                dataset.cfg.held_out_instructions.key,
            )
    return out


def compare(results: dict[str, EvaluationResult], reference: str = "copy_last") -> str:
    """Relative table: each method against a reference row, per split.

    Differences are what this study can defend. Absolute millimetres depend on
    the conversion being right; a ratio between two rows of the same table does
    not.
    """
    lines: list[str] = []
    for split, res in results.items():
        ref = res.accumulators.get(reference)
        if ref is None or ref.overall.n == 0:
            lines.append(f"{split}: no reference row {reference!r}, skipping")
            continue
        ref_sum = ref.overall.summary()
        lines.append(f"{split}  (relative to {reference})")
        lines.append(f"{'method':<24}{'transMAE':>12}{'rotMAE':>12}{'endpoint':>12}")
        lines.append("-" * 60)
        for name, acc in res.accumulators.items():
            s = acc.summary()["overall"]
            if not s.get("n"):
                continue
            lines.append(
                f"{name:<24}"
                f"{s['trans_mae_mm'] / ref_sum['trans_mae_mm']:>12.3f}"
                f"{s['rot_mae_deg'] / ref_sum['rot_mae_deg']:>12.3f}"
                f"{s['endpoint_drift_mm'] / ref_sum['endpoint_drift_mm']:>12.3f}"
            )
        lines.append("")
    return "\n".join(lines)


def baselines_only(
    cfg: DatasetConfig | None = None,
    *,
    splits: Iterable[str] = ("test",),
    **kwargs: Any,
) -> dict[str, EvaluationResult]:
    """A complete results table before any model exists. README step 9."""
    dataset = SonataDataset(cfg)
    predictors = B.build_baselines(dataset.cfg.horizon)
    return evaluate_all_splits(dataset, predictors, splits=splits, **kwargs)


# --------------------------------------------------------------------------
# The model as a predictor
# --------------------------------------------------------------------------


def state_unit_factor(dataset_pose_unit_scale: float, model_unit_scale: float) -> float:
    """Multiplier taking RAW parquet translational state into the checkpoint's unit.

    raw * dataset_scale = metres; metres / model_scale = the model's native unit.
    Same-dataset evaluation is 1.0 (HKBU on HKBU: 0.001/0.001). Rig (metres,
    1.0) into an HKBU-trained head (millimetres, 0.001) is 1000. The inverse of
    this -- 1/model_scale alone -- was shipped once and multiplied HKBU's state
    by 1000 on every HKBU evaluation (160,648 mm). Pure so it can be tested
    without a GPU; the third unit bug in this file earned it a test.
    """
    assert dataset_pose_unit_scale > 0 and model_unit_scale > 0
    return float(dataset_pose_unit_scale) / float(model_unit_scale)


class GrootPredictor:
    """Wraps a GR00T-H policy so it scores in the same table as the baselines.

    All torch and gr00t imports happen in `__init__`, never at module scope.

    The conversion, which is the part worth checking:

    `policy.get_action` returns actions in the dataset's own space. GR00T-H's
    `StateActionProcessor.unapply_action` denormalises and then converts
    REL_XYZ_ROT6D back to absolute, so what comes out is (H, 6) absolute
    xyz + Euler poses for steps t+1 .. t+H -- the same thing SonATA's `action`
    column holds. `gr00t/eval/open_loop_eval.py` compares them directly against
    that column, which is how we know.

    We then put those absolute poses back into reference-relative form against
    `absolute_pose[t]`, because that is the space the ground-truth chunks live
    in. The model uses the same reference internally: its `state.eef_pose` has
    `delta_indices=[0]` and is read from the `action` column, so the reference
    is `action[t]`, which is exactly `absolute_pose[t]`.

    Confirmed on the real checkpoint: the `checkpoint-17000-all` run went through
    this exact path and produced an oracle row of exactly 0.000 mm, so prediction
    and target are ALIGNED -- same episode, same chunk start, same units -- and
    the returned chunk is (H, 6) absolute xyz+Euler as documented.
    `_extract_chunk` still handles (H, 6), (1, H, 6) and (H, 9), asserts on
    anything else, and never silently reshapes.

    Alignment is ALL that row proves, and an earlier version of this docstring
    read it as proof the decode is sound. It is not: `baselines.OracleChunk`
    returns `sample.target` unchanged, so it never enters `unapply_action` and
    never exercises one line of the conversion above. For that claim see
    `sonata_groot.decode_roundtrip`, which pushes ground truth through the real
    processor and measures what comes back. Its answer, on 400 TUM val chunks
    against this project's own statistics: the decode is lossless to ~1e-5 mm
    for ordinary motion -- so the step-1 bias is NOT the REL_XYZ_ROT6D
    anchoring, as docs/PROJECT_REVIEW.md suspected -- but 3.5% of chunks lose
    up to 39.6 mm to the [-5, 5] clip inside `normalize_values_meanstd`, which
    is applied to the TARGET and is unrecoverable.
    """

    name = "groot_h"

    def __init__(
        self,
        dataset: SonataDataset,
        model_path: str,
        embodiment_cfg: Any,
        *,
        device: str = "cuda:0",
        name: str | None = None,
        denoising_steps: int | None = None,
        action_samples: int = 1,
        seed: int | None = None,
        model_unit_scale: float | None = None,
    ):
        from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
        from gr00t.policy.gr00t_policy import Gr00tPolicy

        from .embodiment import register_config

        if name:
            self.name = name
        self.dataset = dataset
        self.cfg = dataset.cfg
        self.embodiment_cfg = embodiment_cfg

        self.tag_value = register_config(embodiment_cfg)
        self.policy = Gr00tPolicy(
            embodiment_tag=self.tag_value, model_path=model_path, device=device
        )
        if denoising_steps is not None:
            self.policy.model.config.num_inference_timesteps = int(denoising_steps)

        # Per-call model inference latency, in seconds. Project 2 runs this
        # policy closed-loop on a UR7e, so the inference budget is a first-class
        # number here, not an afterthought -- and it is the axis the
        # denoising-steps knob below trades against.
        self.denoising_steps = denoising_steps
        self._latencies: list[float] = []

        self.modality_configs = self.policy.modality_configs
        self.loader = LeRobotEpisodeLoader(
            dataset_path=dataset.subset_root,
            modality_configs=self.modality_configs,
            video_backend="torchcodec",
        )
        # LeRobotEpisodeLoader indexes by position in episodes_metadata, not by
        # episode_index. Conflating the two silently evaluates the wrong
        # episodes once any episode is missing from disk.
        self._position = {
            int(meta["episode_index"]): i
            for i, meta in enumerate(self.loader.episodes_metadata)
        }
        self._cached_episode: int | None = None
        self._cached_frame: Any = None
        self.action_samples = int(action_samples)
        assert self.action_samples >= 1, (
            f"action_samples must be >= 1, got {action_samples}"
        )
        self.seed = seed
        # The factor turning THIS CHECKPOINT's action unit into the reader's
        # metres. It is a property of the dataset the checkpoint was TRAINED on,
        # not of the one being evaluated -- those coincide for same-dataset
        # evaluation (hence the default) and differ for transfer. Evaluating an
        # HKBU-trained head (native millimetres) on the rig (native metres) with
        # the rig's own 1.0 is a silent 1000x. See the note in __call__.
        # Metres added to the eef_pose the MODEL is shown, without touching the
        # data or the ground truth. Set by sonata_groot.perturbation to ask the
        # one question open-loop scoring cannot: if the arm had drifted, would
        # the commanded chunk come back?
        #
        # None on every ordinary evaluation, so the scoring path is unchanged.
        self.state_offset_m: np.ndarray | None = None
        # Which state key the offset lands on. `eef_pose` asks "does the policy
        # use absolute position"; `force_torque` asks "does it use contact
        # force", which is a different and -- given that the V1 pose answer was
        # a clean no -- more interesting question. `pose_delta` would ask about
        # velocity, but TUM does not carry it.
        self.state_offset_key: str = "eef_pose"
        # Image-swap ablation (scripts/eval_image_swap.py). None = off, the default.
        # When set, `image_swap(sample) -> (episode_index, t) | None` names another
        # frame whose images replace this sample's, for the streams whose key
        # contains any name in `image_swap_streams` (None = every stream).
        # State, language and the reference pose are left untouched.
        self.image_swap = None
        self.image_swap_streams: set[str] | None = None
        self._swap_cache: tuple[int, Any] | None = None

        self.model_unit_scale = (
            float(self.cfg.pose_unit_scale) if model_unit_scale is None
            else float(model_unit_scale)
        )
        assert self.model_unit_scale > 0, (
            f"model_unit_scale must be positive, got {model_unit_scale}"
        )

        model_horizon = len(self.modality_configs["action"].delta_indices)
        assert model_horizon == self.cfg.horizon, (
            f"the checkpoint predicts {model_horizon} steps but ground-truth "
            f"chunks are {self.cfg.horizon}. Set configs/dataset.yaml:horizon "
            f"and configs/embodiment.yaml:action_horizon to the same value, "
            f"and regenerate temporal_stats.json."
        )
        # A checkpoint trained before the 2026-12-07 alignment fix used action
        # delta_indices 1..H. On next_pose data that model predicts the poses
        # at t+2..t+H+1, one grid step ahead of the target scored here.
        from . import action_alignment as AL

        first_delta = int(self.modality_configs["action"].delta_indices[0])
        detected = AL.detect_alignment(self.loader.dataset_path)
        self.action_alignment = {"checkpoint_first_delta": first_delta,
                                 "dataset": detected}
        if detected is not None:
            expected = AL.action_delta_indices(detected, model_horizon)[0]
            if first_delta != expected:
                logger.warning(
                    "ALIGNMENT MISMATCH: this checkpoint reads action rows from "
                    "t+%d but the dataset stores the %s, so its chunk is one "
                    "step %s the ground truth scored here. Its open-loop numbers "
                    "are not comparable with a model trained after the fix.",
                    first_delta, detected.replace("_", " "),
                    "ahead of" if first_delta > expected else "behind",
                )

    def _episode_frame(self, episode_index: int):
        if self._cached_episode != episode_index:
            position = self._position.get(episode_index)
            assert position is not None, (
                f"episode {episode_index} is not in the loader's metadata"
            )
            self._cached_frame = self.loader[position]
            self._cached_episode = episode_index
        return self._cached_frame

    def __call__(self, sample: EvalSample) -> np.ndarray:
        from copy import deepcopy

        from gr00t.data.dataset.sharded_single_step_dataset import extract_step_data

        frame = self._episode_frame(sample.episode_index)

        observation_configs = deepcopy(self.modality_configs)
        observation_configs.pop("action", None)
        step = extract_step_data(
            frame, sample.t, observation_configs, self.policy.embodiment_tag
        )
        if self.image_swap is not None:
            src = self.image_swap(sample)
            if src is not None:
                ep2, t2 = int(src[0]), int(src[1])
                if self._swap_cache is None or self._swap_cache[0] != ep2:
                    position = self._position.get(ep2)
                    assert position is not None, f"swap episode {ep2} not in loader"
                    self._swap_cache = (ep2, self.loader[position])
                step2 = extract_step_data(
                    self._swap_cache[1], t2, observation_configs, self.policy.embodiment_tag
                )
                for k in step.images:
                    if self.image_swap_streams is None or any(
                            s in k for s in self.image_swap_streams):
                        step.images[k] = step2.images[k]

        # The same unit factor that scales the OUTPUT (below) must scale the
        # translational STATE on the way in, in the other direction. The
        # checkpoint's processor normalises state with the statistics of the
        # dataset it was trained on; feed it a rig eef_pose in metres
        # (~0.5) against HKBU's millimetre mean (~100) and a rig pose_delta
        # (std 2.7e-05 m) against HKBU's std (1.9 mm), and the head sees an
        # out-of-range reference and NO motion. The first rig transfer was
        # measured that way (22.2 mm, sign 0.37) -- closer to a vision-only
        # zero-shot number than a fair transfer. Dividing by model_unit_scale
        # (1/0.001 = 1000: metres -> millimetres) puts the state where the
        # normaliser expects it. Translation components only; rotation and
        # force are unitless here.
        #
        # The factor is dataset_scale / model_scale, NOT 1 / model_scale. The
        # state here is RAW parquet (extract_step_data does not apply the
        # reader's pose_unit_scale), so: raw * dataset_scale = metres, then
        # metres / model_scale = the checkpoint's native unit. Same-dataset
        # evaluation gives 0.001/0.001 = 1, a no-op; rig (1.0) -> HKBU head
        # (0.001) gives 1000. The first version of this divided by model_scale
        # alone, which multiplied HKBU's millimetre state by 1000 on every
        # HKBU evaluation and produced 160,648 mm -- the third time a unit
        # factor has been wrong in this file. Hence the assertion below, and
        # the seed-0 60-episode regression check in the review.
        state_factor = state_unit_factor(self.cfg.pose_unit_scale, self.model_unit_scale)
        translational = {"eef_pose", "pose_delta"}
        observation: dict[str, Any] = {}
        for key, value in step.states.items():
            arr = np.asarray(value, dtype=np.float32)
            if state_factor != 1.0 and key in translational:
                arr = arr.copy()
                arr[..., 0:3] *= state_factor
            # Perturbation: applied ONLY to eef_pose, and only to translation.
            # It goes on after state_factor for the same reason state_factor
            # exists -- the model's normaliser expects its own training unit,
            # and the offset is specified in metres like everything else the
            # reader hands out. pose_delta is deliberately NOT offset: it is a
            # velocity, and a drifted arm has the same velocity, not a
            # different one.
            if self.state_offset_m is not None and key == self.state_offset_key:
                arr = arr.copy()
                off = np.asarray(self.state_offset_m, dtype=np.float32)
                # The unit conversion applies to POSE only. force_torque is
                # newtons and unitless to the reader, so scaling it by a pose
                # factor would silently change the perturbation's size.
                if key in translational:
                    off = off * (state_factor / float(self.cfg.pose_unit_scale))
                arr[..., 0:3] += off
            observation["state"] = observation.get("state", {})
            observation["state"][key] = arr[None, :]
        for key, value in step.images.items():
            observation["video"] = observation.get("video", {})
            observation["video"][key] = np.asarray(value)[None, :]
        observation["language"] = {
            key: [[step.text]]
            for key in self.modality_configs["language"].modality_keys
        }

        # Keyed on (episode, t), not a call counter, so a --max-episodes subset
        # reproduces the full run's numbers on the chunks they share rather than
        # merely being self-consistent. See policy.seed_sampler.
        from .policy import seed_sampler

        call_key = (int(sample.episode_index), int(sample.t))
        start = time.perf_counter()
        draws = []
        for k in range(self.action_samples):
            seed_sampler(self.seed, call_key=call_key, draw=k)
            action_chunk, _ = self.policy.get_action(observation)
            draws.append(self._extract_chunk(action_chunk))
        self._latencies.append(time.perf_counter() - start)
        absolute = A.average_pose_chunks(draws) if len(draws) > 1 else draws[0]

        # Into the reader's units before differencing against its reference
        # pose. GR00T-H trained on the raw parquet and `unapply_action` returns
        # that same native unit, but `SonataDataset.absolute_pose` applies
        # `pose_unit_scale` on read (hkbu.py: HKBU stays native millimetres on
        # disk and is converted mm->m only in this repo's reader). Differencing
        # a millimetre prediction against a metre reference silently produced a
        # ~1000x error -- large enough to look like a diverged model rather than
        # a unit bug, and invisible on TUM and the rig, whose scale is 1.0.
        # Translation only; rotation is unitless (mirrors dataset.py).
        #
        # TRANSFER: the factor belongs to the checkpoint's TRAINING dataset, not
        # this one. They match for same-dataset evaluation, so the default is
        # this dataset's scale; for a cotrain head trained on HKBU and evaluated
        # on the rig they differ.
        #
        # Only the DISPLACEMENT is converted, not the whole pose. `unapply_action`
        # builds its output as (reference + delta), where the reference is this
        # dataset's raw eef_pose and only the delta carries the checkpoint's
        # training scale. Scaling the sum would scale the reference too -- on the
        # rig that is a ~0.5 m base-frame offset, and multiplying it by 0.001
        # moves the whole trajectory to a different point in space, producing
        # ~680 mm of error that looks like catastrophic transfer failure. So
        # recover the raw reference, convert the delta alone, and re-anchor.
        #
        # For same-dataset evaluation model_unit_scale == pose_unit_scale and
        # this is algebraically identical to scaling the pose, which is why the
        # HKBU numbers are unaffected.
        eval_scale = float(self.cfg.pose_unit_scale)
        if self.model_unit_scale != eval_scale:
            absolute = absolute.copy()
            raw_reference = sample.reference_pose[:3] / eval_scale
            delta = absolute[:, 0:3] - raw_reference
            absolute[:, 0:3] = (
                sample.reference_pose[:3] + delta * self.model_unit_scale
            )
        elif eval_scale != 1.0:
            absolute = absolute.copy()
            absolute[:, 0:3] *= eval_scale

        return A.relative_to(sample.reference_pose, absolute)

    def latency_summary(self) -> dict[str, Any]:
        """Model inference latency over the run, in milliseconds.

        The get_action call only -- observation construction and the conversion
        back to reference-relative are excluded, because it is the model forward
        that Project 2's control loop has to fit inside its cycle time. Reported
        with the denoising-step count it was measured at, since that is the knob
        that moves it.
        """
        if not self._latencies:
            return {"n": 0}
        ms = np.asarray(self._latencies) * 1000.0
        return {
            "n": int(ms.size),
            "denoising_steps": self.denoising_steps,
            "action_samples": self.action_samples,
            "seed": self.seed,
            "model_unit_scale": self.model_unit_scale,
            "mean_ms": float(ms.mean()),
            "median_ms": float(np.median(ms)),
            "p95_ms": float(np.percentile(ms, 95)),
            "max_ms": float(ms.max()),
        }

    def _extract_chunk(self, action_chunk: dict[str, Any]) -> np.ndarray:
        """(H, 6) absolute xyz+Euler poses, or a loud failure.

        Delegates to `policy.extract_action_chunk`, the same decoder the
        standalone `GrootHPolicy` uses, so offline evaluation and live inference
        cannot drift apart in how they read the model's output.
        """
        from .policy import extract_action_chunk

        key = self.modality_configs["action"].modality_keys[0]
        return extract_action_chunk(action_chunk, key, self.cfg.horizon)
