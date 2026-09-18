"""Fine-tuning: a thin, auditable wrapper around GR00T-H's own launcher.

This does not reimplement the training loop. `gr00t/experiment/launch_finetune.py`
is the supported entry point, it takes a `FinetuneConfig` through tyro, and it
already handles registration, stats, DeepSpeed and checkpointing. Wrapping it
rather than reproducing it means our configuration is the only thing that can
be wrong.

What this module adds:

- the published Open-H post-training recipe (paper Table S2) as the defaults,
  including a **frozen VLM backbone** -- the paper fine-tunes only the action
  prediction components, following the GR00T-N1.6 protocol, to preserve the
  domain representations while specialising the action expert DiT. There is no
  adapter or LoRA path: GR00T-H has none, and the authors did not use one;
- our modality config registered before the launcher runs;
- the vision-only setting, expressed the way GR00T-H expresses it
  (`state_dropout_prob_per_embodiment = {tag: 1.0}`). Table S2 lists "State
  dropout 100%", so this matches how the model was trained rather than
  overriding it;
- a frozen `runconfig.json` written next to the checkpoints before the first
  step, not after the last;
- an OOM guard that prints the full configuration and the memory ceiling when
  CUDA runs out, so the failure is diagnosable from the log alone.

No torch import at module scope.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import shlex
import subprocess
import sys
from typing import Any, Sequence

from . import runconfig as _runconfig

logger = logging.getLogger(__name__)


# Used only to recognise a GR00T-H checkout on disk. We no longer invoke these
# scripts as subprocesses -- see scripts/groot_entrypoint.py for why -- but
# their presence is still the cheapest way to confirm we found the right tree.
TRAIN_LAUNCHER = "gr00t/experiment/launch_train.py"

OOM_MARKERS = (
    "CUDA out of memory",
    "torch.OutOfMemoryError",
    "CUDA error: out of memory",
)


# --------------------------------------------------------------------------
# Locating the GR00T-H checkout
# --------------------------------------------------------------------------


def groot_h_root(explicit: str | Path | None = None) -> Path:
    """Directory containing `gr00t/` and `open_h/`.

    Order: the argument, then $GROOT_H_ROOT, then the parent of the installed
    `gr00t` package (correct for `pip install -e .`).

    Resolved for one reason only: to fail early, with a message naming the fix,
    when GR00T-H is not installed. Training and statistics run from this
    repository's root through `scripts/groot_entrypoint.py`, and import gr00t
    as a package rather than executing its scripts by path.
    """
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    env = os.environ.get("GROOT_H_ROOT")
    if env:
        candidates.append(Path(env))
    try:
        import gr00t

        candidates.append(Path(gr00t.__file__).resolve().parents[1])
    except ImportError:
        pass

    for candidate in candidates:
        candidate = candidate.expanduser()
        if (candidate / TRAIN_LAUNCHER).exists():
            return candidate

    raise FileNotFoundError(
        "could not locate the GR00T-H checkout. Clone it and install it "
        "editable, or set $GROOT_H_ROOT:\n"
        "    git clone https://github.com/NVIDIA-Medtech/GR00T-H.git\n"
        "    cd GR00T-H && pip install -e .\n"
        f"tried: {[str(c) for c in candidates] or '(nothing)'}"
    )


# --------------------------------------------------------------------------
# Dataset preparation (normalisation statistics)
# --------------------------------------------------------------------------


def entrypoint_path() -> Path:
    """Our in-process launcher, `scripts/groot_entrypoint.py`.

    Everything that reads the registered modality config goes through it, so
    that our `action_horizon` is in effect. See that file's docstring for why a
    plain subprocess call to GR00T-H's launchers is not enough.
    """
    path = Path(__file__).resolve().parents[2] / "scripts" / "groot_entrypoint.py"
    assert path.exists(), f"missing entry point: {path}"
    return path


def prepare_dataset(
    dataset_path: str | Path,
    embodiment_tag: str,
    base_model: str,
    *,
    root: str | Path | None = None,
    include_splits: Sequence[str] | None = ("train",),
    embodiment_configs: Sequence[str | Path] | None = None,
    dry_run: bool = False,
) -> list[list[str]]:
    """Generate `meta/stats.json` and `meta/temporal_stats.json`.

    The equivalent of `open_h/prepare_datasets.sh` steps 2 and 3, minus step 1
    (copying modality.json), which `modality.write_modality_json` does with
    verification.

    Both files are required before training:

      stats.json           per-key mean/std/min/max/q01/q99 over raw parquet;
                           used to normalise state.
      temporal_stats.json  per-timestep stats computed *after* the
                           REL_XYZ_ROT6D conversion, shape (horizon, dim);
                           used to normalise actions. A reference-relative
                           chunk's displacement grows with the horizon -- step 1
                           is 33 ms out, step 50 is 1.7 s out -- so one set of
                           statistics for the whole chunk under-normalises the
                           early steps and over-normalises the late ones.

    Both are horizon-dependent: `gr00t/data/stats.py` reads the registered
    config's `delta_indices` too. They must therefore be regenerated whenever
    `action_horizon` changes, and both run through our entry point so that the
    horizon in effect is ours. Reusing stale statistics after a horizon change
    is a silent miscalibration, which is why runconfig.json records both.

    `embodiment_configs` is what makes "the horizon in effect is ours" true for
    a `--config-dir` profile. The entry point falls back to `configs/embodiment.yaml`
    when it is given none, so without this the stats for every profile were
    computed under the *default* embodiment -- default streams, default horizon
    -- no matter what the profile declared. On an ultrasound-only profile that
    fails loudly (GR00T-H refuses to positionally map 3 config video keys onto
    1 in the dataset); on a profile whose key count happens to match, it would
    have written silently miscalibrated statistics instead.
    """
    entry = entrypoint_path()
    dataset_path = str(Path(dataset_path).expanduser())

    commands = []
    for mode in ("stats", "temporal-stats"):
        cmd = [sys.executable, str(entry), mode, "--dataset-path", dataset_path]
        if include_splits:
            cmd += ["--include-splits", *[str(s) for s in include_splits]]
        for ec in embodiment_configs or []:
            cmd += ["--embodiment-config", str(ec)]
        commands.append(cmd)

    if dry_run:
        for cmd in commands:
            print(shlex.join(cmd))
        return commands

    for cmd in commands:
        _run_streaming(cmd, cwd=Path.cwd(), context={"stage": "prepare_dataset"})

    meta = Path(dataset_path) / "meta"
    for name in ("stats.json", "temporal_stats.json"):
        assert (meta / name).exists(), (
            f"{name} was not produced in {meta}. Training would silently use "
            f"wrong normalisation."
        )
    return commands


# --------------------------------------------------------------------------
# Fine-tuning
# --------------------------------------------------------------------------


def build_train_config(
    dataset_path: str | Path,
    embodiment_cfg: Any,
    train_cfg: dict[str, Any],
) -> dict[str, Any]:
    """The GR00T-H `Config` YAML for one fine-tuning run.

    Why a YAML rather than `launch_finetune.py` flags: `launch_train.py
    --load-config-path` takes a complete `Config` and refuses to mix in CLI
    overrides, so the file that configures the run and the file archived as the
    run's provenance are the same file. It is also how NVIDIA trained the
    released checkpoint (`open_h/gr00t_h_config.yaml`), which means the
    vision-only setting below is expressed in exactly the form it was validated
    in -- rather than guessing how tyro renders a `dict[str, float]` flag.

    Field names come from `Gr00tN1d7Config`, `DataConfig`/`SingleDatasetConfig`
    and `TrainingConfig`. `Config.load_dict` splats each block straight into its
    dataclass, so an unknown key here is a TypeError at launch, not a silently
    ignored setting.
    """
    tag_value = str(embodiment_cfg.tag).lower()
    dropout = float(embodiment_cfg.state_dropout_prob)

    image_target = train_cfg.get("image_size") or [236, 414]
    image_crop = train_cfg.get("image_crop_size") or image_target
    assert len(image_target) == 2 and len(image_crop) == 2, (
        "image_size and image_crop_size must be [height, width]"
    )
    assert image_crop[0] <= image_target[0] and image_crop[1] <= image_target[1], (
        f"image_crop_size {image_crop} must fit inside image_size {image_target}"
    )
    # Table S2: the model sees 224 x 392 under a 95% random crop. Warn rather
    # than fail -- a deliberate ablation on resolution is legitimate, an
    # accidental drift away from the published recipe is not.
    if tuple(image_crop) != (224, 392):
        logger.warning(
            "image_crop_size is %s; the published recipe is 224 x 392 "
            "(Open-H Table S2). Recorded as a deviation in runconfig.json.",
            image_crop,
        )
    crop_ratio = (image_crop[0] / image_target[0], image_crop[1] / image_target[1])
    if not all(0.93 <= r <= 0.97 for r in crop_ratio):
        logger.warning(
            "random crop is %.1f%% x %.1f%% of the padded size; the published "
            "recipe is 95%%.", crop_ratio[0] * 100, crop_ratio[1] * 100,
        )

    # Backbone freezing, per the paper. Asserted rather than merely defaulted:
    # unfreezing the VLM silently changes what the run is, and would not fit the
    # 48 GB budget the rest of this config assumes.
    tune_llm = bool(train_cfg.get("tune_llm", False))
    tune_visual = bool(train_cfg.get("tune_visual", False))
    partial_visual = bool((train_cfg.get("visual_freeze") or {}).get("enabled"))
    assert tune_visual or not partial_visual, (
        "visual_freeze is enabled but tune_visual is false. The partial freeze "
        "subtracts from an unfrozen tower; with tune_visual false GR00T-H also "
        "holds the tower in eval() mode via set_frozen_modules_to_eval_mode, so "
        "the run would train N blocks the backbone believes are frozen."
    )
    if tune_visual and partial_visual:
        # Not a full unfreeze: sonata_groot.visual_freeze re-freezes everything
        # in the tower except the last N blocks, inside the backbone's
        # __init__ and before the optimizer is built.
        logger.info(
            "vision tower is PARTIALLY trainable: last %s block(s) only "
            "(visual_freeze). tune_visual=true is the mechanism that lets the "
            "partial freeze subtract, not a full backbone unfreeze.",
            (train_cfg.get("visual_freeze") or {}).get("unfreeze_last_n"),
        )
    if tune_llm or (tune_visual and not partial_visual):
        logger.warning(
            "VLM backbone is NOT frozen (tune_llm=%s, tune_visual=%s). The "
            "published recipe freezes it and tunes only the action components. "
            "Expect a much larger memory footprint and record this deviation.",
            tune_llm, tune_visual,
        )

    dataset_entry: dict[str, Any] = {
        "dataset_paths": [str(Path(dataset_path).expanduser())],
        "mix_ratio": 1.0,
        "embodiment_tag": tag_value,
    }
    if train_cfg.get("include_splits"):
        dataset_entry["include_splits"] = list(train_cfg["include_splits"])
    if train_cfg.get("exclude_splits"):
        dataset_entry["exclude_splits"] = list(train_cfg["exclude_splits"])

    return {
        "data": {
            "datasets": [dataset_entry],
            "shard_size": int(train_cfg.get("shard_size", 1024)),
            "episode_sampling_rate": float(
                train_cfg.get("episode_sampling_rate", 0.1)
            ),
            "num_shards_per_epoch": int(
                train_cfg.get("num_shards_per_epoch", 100000)
            ),
            # SonATA video is AV1. torchcodec is GR00T-H's only officially
            # supported backend and decodes it; opencv builds frequently do not
            # and fail without raising.
            "video_backend": str(train_cfg.get("video_backend", "torchcodec")),

            # Reproducibility: weight-init draw for the untrained action head,
            # data shuffle order, dropout masks. Fixed so a rerun of one config
            # reproduces, and so an ablation delta can be told apart from seed
            # noise.
            #
            # It lives under `data`, not `training`, because that is where
            # GR00T-H reads it: experiment.py calls `set_seed(config.data.seed)`
            # and passes the same value to TrainingArguments(seed=...), so both
            # effects above still hold. It was under `training` here, which
            # TrainingConfig has no field for -- Config.load_dict raised rather
            # than seeding silently, which is how this was caught.
            "seed": int(train_cfg.get("seed", 42)),

            # Clamp out-of-range frame indices to the episode bounds instead of
            # letting them through. MUST be true whenever any embodiment sets
            # image_history > 1: valid step indices are derived from the action
            # horizon alone (sharded_single_step_dataset.py:396), so step 0 of
            # an episode still asks for frame -(T-1), and a negative index
            # silently wraps to the END of the episode. Default stays False so
            # single-frame runs behave exactly as before.
            "allow_padding": bool(train_cfg.get("allow_padding", False)),
        },
        "model": {
            # Frozen VLM backbone; only the action components train.
            "tune_llm": tune_llm,
            "tune_visual": tune_visual,
            "tune_projector": bool(train_cfg.get("tune_projector", True)),
            "tune_diffusion_model": bool(train_cfg.get("tune_diffusion_model", True)),

            "image_target_size": [int(image_target[0]), int(image_target[1])],
            "image_crop_size": [int(image_crop[0]), int(image_crop[1])],
            "random_rotation_angle": train_cfg.get("random_rotation_angle", 5),
            "color_jitter_params": dict(
                train_cfg.get("color_jitter_params")
                or {"brightness": 0.12, "contrast": 0.15,
                    "saturation": 0.15, "hue": 0.02}
            ),

            # Vision-only. A per-embodiment probability of 1.0 replaces the
            # encoded state features with the learned mask token
            # deterministically, at training time and at inference. The global
            # probability stays 0.0 so nothing else is affected.
            "state_dropout_prob": 0.0,
            "state_dropout_prob_per_embodiment": {tag_value: dropout},

            "model_name": "nvidia/Cosmos-Reason2-2B",
            "use_relative_action": True,
            "load_bf16": False,
            "reproject_vision": False,
            "backbone_trainable_params_fp32": True,
            **_augmentation_block(train_cfg),

            # NOTE: `action_horizon` is deliberately NOT set here. It sizes the
            # diffusion head's noise tensor and must match the checkpoint --
            # `Gr00tN1d7Config.action_horizon` defaults to 50 and the released
            # checkpoint was trained at that value.
            #
            # A shorter *data* horizon is still supported, and is a different
            # knob: the processor pads every action chunk up to
            # `max_action_horizon` and builds an `action_mask` that zeroes the
            # padded steps, so the loss only sees the real ones
            # (processing_gr00t_n1d7.py, "Pad action to max_action_horizon").
            #
            # The consequence worth knowing: because the model always runs at
            # its full internal horizon, shortening the data horizon costs the
            # same compute and the same memory. It is a semantics knob, not a
            # memory knob.
        },
        "training": {
            "optim": str(train_cfg.get("optim", "adamw_torch")),
            "start_from_checkpoint": str(embodiment_cfg.base_model),
            "output_dir": str(train_cfg.get("output_dir", "runs/sonata")),
            "experiment_name": train_cfg.get("experiment_name"),

            # Resume a crashed/interrupted run from a saved checkpoint. Absent
            # unless requested, so a normal run starts fresh. This is HF's
            # resume_from_checkpoint: it restores optimizer, scheduler, step and
            # RNG, not just weights -- a true continue, distinct from
            # start_from_checkpoint above (which only seeds weights from the
            # base model). Set via run_train.py --resume / --resume-from.
            **(
                {"resume_from_checkpoint": str(train_cfg["resume_from_checkpoint"])}
                if train_cfg.get("resume_from_checkpoint")
                else {}
            ),

            "global_batch_size": int(train_cfg.get("global_batch_size", 1)),
            "gradient_accumulation_steps": int(
                train_cfg.get("gradient_accumulation_steps", 1)
            ),
            "learning_rate": float(train_cfg.get("learning_rate", 3e-5)),
            "weight_decay": float(train_cfg.get("weight_decay", 1e-5)),
            "warmup_ratio": float(train_cfg.get("warmup_ratio", 0.05)),
            "max_steps": int(train_cfg.get("max_steps", 20000)),
            "lr_scheduler_type": str(train_cfg.get("lr_scheduler_type", "cosine")),
            "max_grad_norm": float(train_cfg.get("max_grad_norm", 1.0)),

            "save_steps": int(train_cfg.get("save_steps", 1000)),
            "save_total_limit": int(train_cfg.get("save_total_limit", 5)),

            # (seed is set under `data` above -- that is where GR00T-H reads it.)

            "num_gpus": int(train_cfg.get("num_gpus", 1)),
            "dataloader_num_workers": int(train_cfg.get("dataloader_num_workers", 2)),
            "gradient_checkpointing": bool(
                train_cfg.get("gradient_checkpointing", True)
            ),
            "deepspeed_stage": int(train_cfg.get("deepspeed_stage", 2)),
            "bf16": True,
            "tf32": True,

            "use_wandb": bool(train_cfg.get("use_wandb", False)),
            "wandb_project": str(train_cfg.get("wandb_project", "sonata-groot")),
            "logging_steps": int(train_cfg.get("logging_steps", 10)),
        },
    }


def build_multi_train_config(
    dataset_specs: Sequence[dict[str, Any]],
    train_cfg: dict[str, Any],
) -> dict[str, Any]:
    """A training config that co-trains over several (dataset, embodiment) pairs.

    Each spec is ``{"dataset_path": str, "embodiment_cfg": EmbodimentConfig,
    "mix_ratio": float}``. GR00T-H's DataConfig already takes a list of
    per-dataset entries each with its own ``embodiment_tag``, so this emits one
    entry per spec and a ``state_dropout_prob_per_embodiment`` map covering every
    tag. The shared model/training block is built from the first spec via
    ``build_train_config`` (all of it -- optimiser, image size, augmentation --
    is embodiment-independent), then the data block and the dropout map are
    replaced with the full set.

    The embodiments MUST have distinct tags or they collide onto one action
    head: TUM -> TUM_SONATA_FRANKA, HKBU -> NEW_EMBODIMENT. Each keeps its own
    action horizon through its registered modality config (TUM 50, HKBU 16); the
    model runs at its internal max and masks the shorter one, so the two mix
    cleanly. Both datasets are normalised by their own per-embodiment stats, so
    HKBU's millimetres and TUM's metres never share a scale.
    """
    assert dataset_specs, "need at least one dataset spec"
    tags = [str(s["embodiment_cfg"].tag).lower() for s in dataset_specs]
    assert len(set(tags)) == len(tags), (
        f"embodiments must have distinct tags, got {tags}. Co-training two "
        f"datasets on the same tag merges them onto one action head and one "
        f"normalisation."
    )

    first = dataset_specs[0]
    config = build_train_config(
        first["dataset_path"], first["embodiment_cfg"], train_cfg
    )

    datasets: list[dict[str, Any]] = []
    dropout_map: dict[str, float] = {}
    for spec in dataset_specs:
        cfg = spec["embodiment_cfg"]
        tag_value = str(cfg.tag).lower()
        entry: dict[str, Any] = {
            "dataset_paths": [str(Path(spec["dataset_path"]).expanduser())],
            "mix_ratio": float(spec.get("mix_ratio", 1.0)),
            "embodiment_tag": tag_value,
        }
        if train_cfg.get("include_splits"):
            entry["include_splits"] = list(train_cfg["include_splits"])
        if train_cfg.get("exclude_splits"):
            entry["exclude_splits"] = list(train_cfg["exclude_splits"])
        datasets.append(entry)
        dropout_map[tag_value] = float(cfg.state_dropout_prob)

    config["data"]["datasets"] = datasets
    config["model"]["state_dropout_prob_per_embodiment"] = dropout_map
    return config


def _augmentation_block(train_cfg: dict[str, Any]) -> dict[str, Any]:
    """Coarse pixel dropout and multi-view dropout, per Table S2.

    Both TODO(workstation)s here are now answered, against GR00T-H d8369db with
    the package installed, and the answer for both is *the parameter does not
    exist*. So this block emits nothing and both are recorded as deviations by
    `recipe_deviations` instead. Read that as a finding about GR00T-H's public
    config surface, not as a decision to drop two augmentations:

    coarse_pixel_dropout
        `extra_augmentation_config` is real, but `get_augmentation_transforms`
        reads exactly two keys from it -- "background_noise_transforms" and
        "masked_region_transforms" (image_augmentations.py:451,462). Anything
        else, including the "coarse_dropout_transforms" this used to emit, is
        never looked at. It does not raise; it is dropped. That is the failure
        this function's old docstring said it was avoiding, and it was the live
        behaviour: the run trained without the augmentation while reporting
        full recipe compliance.

    multi_view_dropout
        No per-view dropout exists anywhere in the checkout -- no
        view_dropout/multi_view/drop_view symbol, and ModelConfig's only
        dropout fields are attn_dropout and state_dropout_prob{,_per_embodiment},
        which are unrelated. `multi_view_dropout_prob` was a guessed name, and
        emitting it made Config.load_dict raise a TypeError at launch.

    If a future GR00T-H adds either, wire it up here and drop the matching
    entry from `recipe_deviations`.
    """
    return {}


def recipe_deviations(train_cfg: dict[str, Any], embodiment_cfg: Any) -> dict[str, Any]:
    """Where this run departs from the published recipe (Open-H Table S2).

    Recorded in runconfig.json so a result can be attributed to the recipe or
    to a departure from it, months later, without anyone remembering.
    """
    published = {
        "action_horizon": 50,
        "image_crop_size": [224, 392],
        "random_rotation_angle": 5,
        "coarse_pixel_dropout": 0.5,
        "multi_view_dropout": 0.25,
        "state_dropout_prob": 1.0,
        "learning_rate": 3e-5,
        "weight_decay": 1e-5,
        "warmup_ratio": 0.05,
        "max_grad_norm": 1.0,
        "lr_scheduler_type": "cosine",
        "optim": "adamw_torch",
        "tune_llm": False,
        "tune_visual": False,
        "color_jitter_params": {
            "brightness": 0.12, "contrast": 0.15, "saturation": 0.15, "hue": 0.02
        },
    }
    actual = dict(train_cfg)
    actual["action_horizon"] = int(embodiment_cfg.action_horizon)
    actual["state_dropout_prob"] = float(embodiment_cfg.state_dropout_prob)

    out: dict[str, Any] = {}
    for key, want in published.items():
        got = actual.get(key, want)
        if isinstance(want, float) and isinstance(got, (int, float)):
            differs = abs(float(got) - want) > 1e-12
        else:
            differs = got != want
        if differs:
            out[key] = {"published": want, "this_run": got}

    # Two Table S2 augmentations GR00T-H d8369db cannot express at all (see
    # _augmentation_block). They are recorded as deviations UNCONDITIONALLY --
    # not only when train.yaml asks for them -- because the published recipe
    # applies them and this run cannot, whatever the config says. The keys were
    # removed from train.yaml once it was confirmed they did nothing; that must
    # not make the deviation disappear from the record.
    unsupported = {
        "coarse_pixel_dropout": (
            "extra_augmentation_config accepts only background_noise_transforms "
            "and masked_region_transforms; any other key is silently ignored"
        ),
        "multi_view_dropout": (
            "no per-view dropout parameter exists in GR00T-H at this commit"
        ),
    }
    for key, why in unsupported.items():
        requested = train_cfg.get(key)
        out[key] = {
            "published": published[key],
            "this_run": None,
            "note": (
                f"not expressible in GR00T-H, not applied: {why}"
                + (f" (train.yaml still requests {requested})" if requested else "")
            ),
        }

    # A per-axis reweighting is a departure from the published objective, which
    # is one unweighted L2 over the whole action vector. Reporting the
    # decomposition is not -- `loss_axes.weighted_total` returns the original
    # tensor untouched at the default weights -- so only a non-neutral config
    # is recorded, and it is recorded whether or not anyone remembers to say so.
    axes_cfg = train_cfg.get("loss_axes")
    if axes_cfg and axes_cfg.get("enabled"):
        from . import loss_axes as _axes
        parsed = _axes.config_from_dict(axes_cfg)
        if parsed is not None and not parsed.neutral:
            out["loss_axes"] = {
                "published": "single unweighted L2 over all action dimensions",
                "this_run": parsed.to_dict(),
                "note": (
                    "flow-matching loss reweighted per axis group; the "
                    "comparable control is the same config at weights 1/1/1, "
                    "which is bit-identical to the published objective"
                ),
            }

    # Table S2's action normalisation is one temporal z-score over all data.
    # Splitting it by contact stage is a deviation and must be attributable.
    sn = train_cfg.get("stage_normalization")
    if sn and sn.get("enabled"):
        out["action_normalization"] = {
            "published": "temporal z-score, one set of statistics (marginal)",
            "this_run": f"per contact stage, threshold {sn.get('contact_force_n', 3.0)} N",
            "note": (
                "the comparable control is the same config with "
                "stage_normalization disabled"
            ),
        }

    # `tune_visual: true` is already recorded above, and on its own it reads as
    # a full backbone unfreeze -- 316 M parameters. When visual_freeze is on it
    # is not: the flag is what lets the partial freeze subtract, and what
    # actually trains is the last N blocks. Recorded so the deviation table
    # says which experiment this was.
    vf = train_cfg.get("visual_freeze")
    if vf and vf.get("enabled"):
        from . import visual_freeze as _vf
        parsed = _vf.config_from_dict(vf)
        assert parsed is not None
        out["visual_adaptation"] = {
            "published": "vision tower fully frozen (tune_visual: false)",
            "this_run": (
                f"last {parsed.unfreeze_last_n} of "
                f"{parsed.expect_blocks} vision blocks trainable"
            ),
            "note": (
                "tune_visual: true above is the mechanism, not the extent -- "
                "sonata_groot.visual_freeze re-freezes every vision parameter "
                "outside the last N blocks (patch_embed, pos_embed, merger and "
                "the three deepstack mergers included). The comparable control "
                "is the same config with tune_visual: false and no "
                "visual_freeze block."
            ),
            "lr_scale": parsed.lr_scale,
        }

    recipe_init = train_cfg.get("recipe_initialization")
    if recipe_init and recipe_init != embodiment_cfg.base_model:
        out["initialization"] = {
            "published": recipe_init,
            "this_run": embodiment_cfg.base_model,
            "note": (
                "Table S2's initialization is the recipe for producing GR00T-H "
                "from the general model. This study fine-tunes GR00T-H itself. "
                "Different experiments; both defensible. See configs/train.yaml."
            ),
        }
    return out


def write_train_config(
    config: dict[str, Any], path: str | Path
) -> Path:
    """Serialise the training config to YAML."""
    import yaml

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    return path


def build_launch_argv(
    config_path: str | Path,
    num_gpus: int = 1,
    embodiment_configs: Sequence[str | Path] | None = None,
) -> list[str]:
    """torchrun invocation for our entry point.

    Not `gr00t/experiment/launch_train.py` directly: that starts a fresh
    interpreter which re-registers NVIDIA's modality config and never sees
    ours. `scripts/groot_entrypoint.py` registers ours first and then runs the
    same three lines launch_train.py's `--load-config-path` branch runs.

    Pass `embodiment_configs` when co-training several embodiments: every one is
    registered before the run, so both action heads exist. Omit it for a
    single-embodiment run (the entry point defaults to configs/embodiment.yaml).

    Everything else lives in the YAML, because `--load-config-path` refuses to
    be combined with CLI overrides.
    """
    argv = [
        "torchrun",
        f"--nproc_per_node={int(num_gpus)}",
        "--master_port=29500",
        str(entrypoint_path()),
        "train",
        "--config", str(config_path),
    ]
    for ec in embodiment_configs or []:
        argv += ["--embodiment-config", str(ec)]
    return argv


def run_finetune(
    dataset_path: str | Path,
    embodiment_cfg: Any,
    train_cfg: dict[str, Any],
    *,
    run_config: "_runconfig.RunConfig | None" = None,
    root: str | Path | None = None,
    embodiment_configs: Sequence[str | Path] | None = None,
    dry_run: bool = False,
) -> int:
    """Launch fine-tuning. Returns the launcher's exit code.

    The run config and the training YAML are written to `output_dir` before the
    first step, not after the last. A crashed run still leaves a record of what
    it was trying to do.

    `embodiment_configs` must name the profile's own embodiment.yaml, for the
    same reason `prepare_dataset` takes it: the entry point registers
    `configs/embodiment.yaml` when given nothing, so a `--config-dir` run would
    otherwise train the default embodiment while reporting the profile's.
    """
    # Resolved only to fail early with a useful message if GR00T-H is not
    # installed; the entry point itself runs from this repository's root.
    groot_h_root(root)
    cwd = Path.cwd()
    output_dir = Path(train_cfg.get("output_dir", "runs/sonata")).expanduser()
    config = build_train_config(dataset_path, embodiment_cfg, train_cfg)

    output_dir.mkdir(parents=True, exist_ok=True)
    config_path = write_train_config(config, output_dir / "train_config.yaml")
    argv = build_launch_argv(
        config_path.resolve(),
        int(train_cfg.get("num_gpus", 1)),
        embodiment_configs=embodiment_configs,
    )

    if dry_run:
        print(f"# training config written to {config_path}")
        print(shlex.join(argv))
        return 0

    if run_config is not None:
        run_config.assert_consistent()
        run_config.save(output_dir / "runconfig.json")
        print(run_config.summary())
    (output_dir / "launch_command.txt").write_text(shlex.join(argv) + "\n")

    context = {
        "stage": "finetune",
        "output_dir": str(output_dir),
        "argv": argv,
        "train_config": config,
        "embodiment": embodiment_cfg.to_dict(),
    }
    # Ultrasound augmentation travels as an environment variable, not as a key
    # in the generated GR00T config: `Config.load_dict` raises on fields it does
    # not define, and there is no supported config surface for adding an image
    # transform (see sonata_groot.us_augment.install). The entry point reads it
    # back and installs the patch before `run()`.
    env: dict[str, str] = {}
    us_aug = train_cfg.get("us_augmentation")
    if us_aug and us_aug.get("enabled"):
        from . import us_augment as _usa
        _usa.config_from_dict(us_aug)          # validate here, before the GPU
        env["SONATA_US_AUGMENT"] = json.dumps(us_aug)
    # Per-axis loss decomposition, same reasoning and the same channel: no
    # GR00T-H config field exists for it (sonata_groot.loss_axes.install).
    axes = train_cfg.get("loss_axes")
    if axes and axes.get("enabled"):
        from . import loss_axes as _axes
        _axes.config_from_dict(axes)           # validate here, before the GPU
        env["SONATA_LOSS_AXES"] = json.dumps(axes)
    # Per-stage action normalisation. The statistics file is read here rather
    # than in the entry point so a missing or malformed one fails at launch,
    # not forty minutes into a run.
    # Selective visual adaptation. Same channel, same reason: GR00T-H's vision
    # trainability is one boolean and `Config.load_dict` rejects any key it
    # does not define, so "last 4 blocks" cannot travel in the generated config.
    freeze = train_cfg.get("visual_freeze")
    if freeze and freeze.get("enabled"):
        from . import visual_freeze as _vf
        _vf.config_from_dict(freeze)           # validate here, before the GPU
        assert train_cfg.get("tune_visual"), (
            "visual_freeze is enabled but tune_visual is false. The partial "
            "freeze subtracts from an unfrozen tower; with tune_visual false "
            "GR00T-H also holds the tower in eval() mode, so the run would "
            "train four blocks the backbone believes are frozen."
        )
        env["SONATA_VISUAL_FREEZE"] = json.dumps(freeze)
    mirror = train_cfg.get("checkpoint_mirror")
    if mirror and mirror.get("enabled"):
        from . import checkpoint_mirror as _cm
        _cm.config_from_dict(mirror)           # validate here, before the GPU
        env["SONATA_CHECKPOINT_MIRROR"] = json.dumps(mirror)
    audit = train_cfg.get("transform_audit")
    if audit and audit.get("enabled"):
        # Ship the RESOLVED augmentation parameters, not the request. The
        # audit's whole job is to describe the pipeline that will actually be
        # built, and `config` is where those values were settled.
        model_cfg = config.get("model", {})
        payload = dict(audit)
        # `shortest_image_edge` and `crop_fraction` are NOT emitted by
        # build_train_config -- the processor supplies its own defaults
        # (processing_gr00t_n1d7.py:162-163) and nothing here overrides them.
        # They are mirrored rather than passed as None, because None would
        # build a different pipeline from the one that trains.
        payload["params"] = {
            "image_target_size": model_cfg.get("image_target_size"),
            "image_crop_size": model_cfg.get("image_crop_size"),
            "random_rotation_angle": model_cfg.get("random_rotation_angle"),
            "color_jitter_params": model_cfg.get("color_jitter_params"),
            "shortest_image_edge": model_cfg.get("shortest_image_edge", 256),
            "crop_fraction": model_cfg.get("crop_fraction", 0.95),
        }
        missing = [k for k, v in payload["params"].items() if v is None]
        assert not missing, (
            f"transform_audit is enabled but build_train_config emitted no "
            f"{missing}; the audit would describe a pipeline this run does not "
            f"build. Set them in train.yaml or disable transform_audit."
        )
        env["SONATA_TRANSFORM_AUDIT"] = json.dumps(payload)
    stage_norm = train_cfg.get("stage_normalization")
    if stage_norm and stage_norm.get("enabled"):
        from . import normalize as _nz
        stats_path = Path(stage_norm["stats"]).expanduser()
        assert stats_path.exists(), (
            f"stage_normalization.stats not found: {stats_path}. Fit it with "
            f"scripts/fit_stage_stats.py on the TRAIN split first."
        )
        _nz.StagedTemporalStats.load(stats_path)       # validate
        env["SONATA_STAGE_NORM"] = json.dumps(
            {"stats": str(stats_path.resolve()),
             "force_key": stage_norm.get("force_key", "force_torque")}
        )
    return _run_streaming(argv, cwd=cwd, context=context, check=False, env=env)


# --------------------------------------------------------------------------
# Memory
# --------------------------------------------------------------------------


def log_peak_memory(label: str = "") -> dict[str, float]:
    """Peak CUDA allocation since the last reset, in GiB.

    Call at the end of every run. Three 480x640 streams is where the 48 GB
    goes, and nobody should have to rediscover the ceiling by running out of it
    400 episodes in.
    """
    try:
        import torch
    except ImportError:
        return {}
    if not torch.cuda.is_available():
        return {}

    gib = 2**30
    stats = {
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / gib,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / gib,
        "total_gib": torch.cuda.get_device_properties(0).total_memory / gib,
    }
    stats["headroom_gib"] = stats["total_gib"] - stats["peak_reserved_gib"]
    logger.info(
        "%speak allocated %.1f GiB, reserved %.1f GiB of %.1f GiB "
        "(%.1f GiB headroom)",
        f"{label}: " if label else "",
        stats["peak_allocated_gib"], stats["peak_reserved_gib"],
        stats["total_gib"], stats["headroom_gib"],
    )
    return stats


def report_oom(context: dict[str, Any], tail: Sequence[str] = ()) -> None:
    """Print the full configuration when CUDA runs out of memory.

    An OOM traceback on its own says nothing about which knob caused it. This
    prints every knob, the observed ceiling, and the order to turn them down.
    """
    print("\n" + "=" * 78, file=sys.stderr)
    print("CUDA OUT OF MEMORY -- full configuration follows", file=sys.stderr)
    print("=" * 78, file=sys.stderr)
    print(json.dumps(context, indent=2, default=str), file=sys.stderr)

    memory = log_peak_memory("at OOM")
    if memory:
        print(json.dumps(memory, indent=2), file=sys.stderr)

    print(
        "\nTurn these down, in this order -- each is roughly independent:\n"
        "  1. image_crop_size / image_size in configs/train.yaml. Visual tokens\n"
        "     scale with resolution and this is the largest single lever.\n"
        "     GR00T-H's own recipe uses 224x392, well below SonATA's 480x640.\n"
        "  2. streams. Dropping tpv_camera removes a third of the visual\n"
        "     tokens, and it is the view least likely to carry probe-relevant\n"
        "     signal. Record the ablation rather than treating it as a fix.\n"
        "  3. global_batch_size, compensating with\n"
        "     gradient_accumulation_steps to keep the effective batch.\n"
        "  4. gradient_checkpointing: true, if it is not already.\n"
        "\n"
        "NOT the action horizon. The model always runs at its internal\n"
        "max_action_horizon and pads shorter chunks, so shortening it costs\n"
        "the same memory and only changes what the loss mask covers.\n",
        file=sys.stderr,
    )


# --------------------------------------------------------------------------


def _run_streaming(
    argv: Sequence[str],
    cwd: Path,
    context: dict[str, Any],
    *,
    check: bool = True,
    env: dict[str, str] | None = None,
) -> int:
    """Run a subprocess, echoing output, watching for OOM.

    `env` adds variables to the child's environment without mutating this
    process's -- a run that sets a knob must not leak it into whatever the
    caller does next.
    """
    logger.info("(cd %s && %s)", cwd, shlex.join(list(argv)))
    child_env = {**os.environ, **(env or {})}
    proc = subprocess.Popen(
        list(argv), cwd=str(cwd), stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True, bufsize=1, env=child_env,
    )
    tail: list[str] = []
    saw_oom = False
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        tail.append(line.rstrip("\n"))
        del tail[:-200]
        if any(marker in line for marker in OOM_MARKERS):
            saw_oom = True
    code = proc.wait()

    if saw_oom:
        report_oom(context, tail)
    if check and code != 0:
        raise subprocess.CalledProcessError(code, list(argv))
    return code
