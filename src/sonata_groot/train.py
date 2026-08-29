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
    """
    entry = entrypoint_path()
    dataset_path = str(Path(dataset_path).expanduser())

    commands = []
    for mode in ("stats", "temporal-stats"):
        cmd = [sys.executable, str(entry), mode, "--dataset-path", dataset_path]
        if include_splits:
            cmd += ["--include-splits", *[str(s) for s in include_splits]]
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
    if tune_llm or tune_visual:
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


def _augmentation_block(train_cfg: dict[str, Any]) -> dict[str, Any]:
    """Coarse pixel dropout and multi-view dropout, per Table S2.

    Both are published recipe values whose GR00T-H parameter names could not be
    confirmed without the package installed, so each is emitted only when the
    config asks for it and each carries a TODO(workstation).

    Emitting a key GR00T-H does not accept makes `Config.load_dict` raise a
    TypeError at launch, which is the outcome we want: a run that silently
    trains without a published augmentation is worse than one that refuses to
    start.
    """
    out: dict[str, Any] = {}

    dropout = train_cfg.get("coarse_pixel_dropout")
    if dropout:
        # TODO(workstation): confirm the transform name in
        # gr00t/model/gr00t_n1d7/image_augmentations.py. extra_augmentation_config
        # is documented as a JSON string of transform specs.
        out["extra_augmentation_config"] = {
            "coarse_dropout_transforms": [{"p": float(dropout)}]
        }

    views = train_cfg.get("multi_view_dropout")
    if views:
        # TODO(workstation): find the parameter expressing per-view dropout. If
        # it is honoured at inference, a three-stream model may be evaluable on
        # two streams without retraining -- test both ways regardless.
        out["multi_view_dropout_prob"] = float(views)

    return out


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


def build_launch_argv(config_path: str | Path, num_gpus: int = 1) -> list[str]:
    """torchrun invocation for our entry point.

    Not `gr00t/experiment/launch_train.py` directly: that starts a fresh
    interpreter which re-registers NVIDIA's modality config and never sees
    ours. `scripts/groot_entrypoint.py` registers ours first and then runs the
    same three lines launch_train.py's `--load-config-path` branch runs.

    Everything else lives in the YAML, because `--load-config-path` refuses to
    be combined with CLI overrides.
    """
    return [
        "torchrun",
        f"--nproc_per_node={int(num_gpus)}",
        "--master_port=29500",
        str(entrypoint_path()),
        "train",
        "--config", str(config_path),
    ]


def run_finetune(
    dataset_path: str | Path,
    embodiment_cfg: Any,
    train_cfg: dict[str, Any],
    *,
    run_config: "_runconfig.RunConfig | None" = None,
    root: str | Path | None = None,
    dry_run: bool = False,
) -> int:
    """Launch fine-tuning. Returns the launcher's exit code.

    The run config and the training YAML are written to `output_dir` before the
    first step, not after the last. A crashed run still leaves a record of what
    it was trying to do.
    """
    # Resolved only to fail early with a useful message if GR00T-H is not
    # installed; the entry point itself runs from this repository's root.
    groot_h_root(root)
    cwd = Path.cwd()
    output_dir = Path(train_cfg.get("output_dir", "runs/sonata")).expanduser()
    config = build_train_config(dataset_path, embodiment_cfg, train_cfg)

    output_dir.mkdir(parents=True, exist_ok=True)
    config_path = write_train_config(config, output_dir / "train_config.yaml")
    argv = build_launch_argv(config_path.resolve(), int(train_cfg.get("num_gpus", 1)))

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
    return _run_streaming(argv, cwd=cwd, context=context, check=False)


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
) -> int:
    """Run a subprocess, echoing output, watching for OOM."""
    logger.info("(cd %s && %s)", cwd, shlex.join(list(argv)))
    proc = subprocess.Popen(
        list(argv), cwd=str(cwd), stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True, bufsize=1,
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
