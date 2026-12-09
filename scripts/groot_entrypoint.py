#!/usr/bin/env python3
"""In-process entry point for GR00T-H's stats and training, with our modality
config registered first.

Why this file exists
--------------------
`open_h/embodiments/__init__.py` auto-registers NVIDIA's SonATA modality config
whenever anything imports it, and both of GR00T-H's launcher scripts import it
at module scope. `sonata_groot.embodiment.register_config()` overrides that
registration -- but only in the process that calls it.

Launching `gr00t/experiment/launch_train.py` as a subprocess therefore starts a
*fresh* interpreter that re-registers NVIDIA's config and never sees ours. The
result is a data pipeline running at NVIDIA's action horizon of 50 while our
evaluation expects whatever `configs/embodiment.yaml` says, which is a real and
easily-missed mismatch: `gr00t/data/stats.py` reads `delta_indices` too, so
`temporal_stats.json` would be written at the wrong horizon as well.

This script is the fix. It registers our config, then calls the same functions
the GR00T-H launchers call, in the same process:

    stats           -> gr00t.data.stats.main
    temporal-stats  -> gr00t.experiment.launch_finetune.calculate_norm_stats_only
    train           -> gr00t.experiment.experiment.run

Each mode is a few lines and every line mirrors one in GR00T-H. It is not a
reimplementation of anything.

When `action_horizon` equals NVIDIA's 50 the override is a no-op and this path
is equivalent to calling their launchers directly. It is used unconditionally so
there is only one code path to be correct.

Run under torchrun for training:

    torchrun --nproc_per_node=1 scripts/groot_entrypoint.py train --config <yaml>
"""

from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import glob
import logging
import os
from pathlib import Path
import subprocess
import sys


def ensure_libcuda_linkable() -> None:
    """Make `libcuda.so` findable by the linker, for Triton's JIT compile.

    Triton (pulled in by DeepSpeed's ops, by torch.compile/inductor, or by the
    trainer's model-unwrap probe) compiles a small CUDA helper at runtime and
    links it with `-lcuda`. `libcuda.so` is the NVIDIA *driver* library, not
    part of any CUDA-toolkit pip wheel, and the driver installs only the
    versioned `libcuda.so.1`. gcc's `-lcuda` needs the unversioned name, so on
    a machine whose driver shipped no dev symlink the compile fails with:

        /usr/bin/ld: cannot find -lcuda

    This locates the real `libcuda.so.1`, drops an unversioned symlink to it in
    a per-user directory, and puts that directory on LIBRARY_PATH (link time)
    and LD_LIBRARY_PATH (load time). No root, no driver reinstall. A no-op when
    the linker can already resolve it, or on a CPU-only box.
    """
    if os.environ.get("SONATA_SKIP_LIBCUDA_FIX"):
        return

    # Already resolvable? Ask the compiler; cheaper than guessing.
    try:
        probe = subprocess.run(
            ["gcc", "-lcuda", "-o", os.devnull, "-xc", "-"],
            input="int main(void){return 0;}",
            capture_output=True, text=True, timeout=30,
        )
        if probe.returncode == 0:
            return
    except (OSError, subprocess.TimeoutExpired):
        pass  # no gcc, or it hung -- fall through and try the symlink anyway

    candidates: list[str] = []
    for pattern in (
        "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
        "/usr/lib64/libcuda.so.1",
        "/usr/local/cuda*/lib64/stubs/libcuda.so",
        "/usr/lib/x86_64-linux-gnu/libcuda.so",
    ):
        candidates.extend(sorted(glob.glob(pattern)))
    # Last resort: a full scan, bounded to the usual roots.
    if not candidates:
        for root in ("/usr/lib", "/usr/local", "/opt"):
            candidates.extend(sorted(glob.glob(f"{root}/**/libcuda.so*", recursive=True)))

    real = next((c for c in candidates if os.path.exists(c)), None)
    if real is None:
        logging.warning(
            "could not locate libcuda.so.1; if training fails with "
            "'cannot find -lcuda', the NVIDIA driver library is missing from "
            "the usual paths -- find it and add its directory to LIBRARY_PATH"
        )
        return

    stub_dir = Path(
        os.environ.get("SONATA_LIBCUDA_DIR", Path.home() / ".cache" / "sonata-groot" / "cuda_stub")
    )
    stub_dir.mkdir(parents=True, exist_ok=True)
    link = stub_dir / "libcuda.so"
    try:
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(real)
    except OSError as exc:
        logging.warning("could not create libcuda.so symlink in %s: %s", stub_dir, exc)
        return

    for var in ("LIBRARY_PATH", "LD_LIBRARY_PATH"):
        parts = [p for p in os.environ.get(var, "").split(os.pathsep) if p]
        if str(stub_dir) not in parts:
            os.environ[var] = os.pathsep.join([str(stub_dir), *parts])
    logging.info("linked libcuda.so -> %s (for Triton's JIT compile)", real)


def register_our_config(embodiment_config: str | None):
    """Override the auto-registered SonATA modality config with ours.

    Returns the loaded EmbodimentConfig so callers can read the tag.
    """
    from sonata_groot.embodiment import load_embodiment_config, register_config

    cfg = load_embodiment_config(embodiment_config)
    tag_value = register_config(cfg)
    horizon = int(cfg.action_horizon)

    from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS

    deltas = list(MODALITY_CONFIGS[tag_value]["action"].delta_indices)
    registered = len(deltas)
    assert registered == horizon, (
        f"registration did not take: {tag_value} still has horizon "
        f"{registered}, expected {horizon}"
    )
    logging.info(
        "registered %s with action horizon %d (action_alignment %s, delta_indices %d..%d)",
        tag_value, horizon, cfg.action_alignment, deltas[0], deltas[-1],
    )
    return cfg


def mode_stats(args) -> int:
    """meta/stats.json and meta/relative_stats.json."""
    from gr00t.data.embodiment_tags import EmbodimentTag
    import gr00t.data.stats as stats

    cfg = register_our_config((args.embodiment_config or [None])[0])
    stats.main(
        dataset_path=Path(args.dataset_path),
        embodiment_tag=EmbodimentTag.resolve(cfg.tag),
        include_splits=list(args.include_splits) or None,
        exclude_splits=list(args.exclude_splits) or None,
    )
    return 0


def mode_temporal_stats(args) -> int:
    """meta/temporal_stats.json -- per-timestep, shape (horizon, dim).

    Computed after the REL_XYZ_ROT6D conversion, so it is horizon-dependent and
    is the file most likely to be silently stale after a horizon change.
    """
    from gr00t.configs.finetune_config import FinetuneConfig
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.experiment.launch_finetune import calculate_norm_stats_only

    cfg = register_our_config((args.embodiment_config or [None])[0])
    ft = FinetuneConfig(
        base_model_path=cfg.base_model,
        dataset_path=str(args.dataset_path),
        embodiment_tag=EmbodimentTag.resolve(cfg.tag),
        include_splits=list(args.include_splits) or None,
        exclude_splits=list(args.exclude_splits) or None,
        calculate_norm_stats=True,
        stats_num_workers=args.stats_num_workers,
    )
    calculate_norm_stats_only(ft)
    return 0


def mode_train(args) -> int:
    """Fine-tuning, from the YAML written by sonata_groot.train.

    Registers every embodiment config given. A single-embodiment run passes one
    (or none, defaulting to configs/embodiment.yaml); a co-training run passes
    one per dataset so both action heads exist before the run starts.
    """
    from gr00t.configs.base_config import get_default_config
    from gr00t.experiment.experiment import run

    configs = args.embodiment_config or [None]
    for ec in configs:
        register_our_config(ec)

    config_path = Path(args.config)
    assert config_path.exists(), f"training config not found: {config_path}"

    # These three lines are launch_train.py's --load-config-path branch.
    config = get_default_config().load(config_path)
    config.load_config_path = None

    # Cross-check the two config files against each other. image_history lives
    # in the embodiment config and allow_padding in the training config, so
    # nothing else sees both. Getting it wrong does not raise -- a negative
    # frame index wraps to the end of the episode and the run trains on frames
    # from the WRONG part of the trajectory, for hours, silently.
    if args.embodiment_config:
        from sonata_groot.embodiment import load_embodiment_config

        hist = {ec: int(load_embodiment_config(ec).image_history)
                for ec in args.embodiment_config}
        worst = max(hist.values())
        if worst > 1 and not getattr(config.data, "allow_padding", False):
            offenders = [e for e, t in hist.items() if t > 1]
            raise SystemExit(
                f"image_history > 1 requires `allow_padding: true` in the training "
                f"config, and it is off.\n"
                f"  embodiments asking for history: {offenders}\n"
                f"  without padding, step 0 requests frame -{worst - 1}, which "
                f"wraps to the END of the episode and trains on wrong frames "
                f"without raising.\n"
                f"  fix: add `allow_padding: true` to the train.yaml used for "
                f"this run."
            )

    # Ultrasound-physics augmentation, opt-in per profile. Passed by
    # sonata_groot.train.run_finetune as SONATA_US_AUGMENT rather than as a
    # config key, because GR00T-H's Config.load_dict rejects fields it does not
    # define and there is no supported surface for adding an image transform.
    # Must run BEFORE `run()`: the processor resolves the transform builder
    # when it is constructed, which happens inside.
    raw = os.environ.get("SONATA_US_AUGMENT")
    if raw:
        import json

        from sonata_groot import us_augment

        record = us_augment.install(us_augment.config_from_dict(json.loads(raw)))
        logging.info("ultrasound augmentation: %s", record)

    # Per-axis loss decomposition, passed the same way and for the same reason.
    # Also must run BEFORE `run()`: it patches the action head's forward and the
    # trainer's compute_loss, and both are bound when the trainer is built
    # inside. At the default weights it only adds log lines -- the scalar handed
    # to the optimiser is the original tensor, returned untouched.
    raw_axes = os.environ.get("SONATA_LOSS_AXES")
    if raw_axes:
        import json

        from sonata_groot import loss_axes

        record = loss_axes.install(loss_axes.config_from_dict(json.loads(raw_axes)))
        logging.info("per-axis loss: %s", record)

    # Per-stage action normalisation. Must run BEFORE `run()`: it patches
    # StateActionProcessor, which the data pipeline instantiates inside.
    raw_norm = os.environ.get("SONATA_STAGE_NORM")
    if raw_norm:
        import json

        from sonata_groot import normalize as _nz

        spec = json.loads(raw_norm)
        record = _nz.install_per_stage(
            _nz.StagedTemporalStats.load(spec["stats"]),
            force_key=spec.get("force_key", "force_torque"),
        )
        logging.info("per-stage normalisation: %s", record)

    # Selective visual adaptation (V1: last 4 vision blocks). Must run BEFORE
    # `run()`: it patches Qwen3Backbone.set_trainable_parameters, which is
    # called inside the backbone's __init__ when the pipeline builds the model.
    # GR00T-H's own surface is one boolean, so there is no config key for this.
    raw_freeze = os.environ.get("SONATA_VISUAL_FREEZE")
    if raw_freeze:
        import json

        from sonata_groot import visual_freeze

        record = visual_freeze.install(
            visual_freeze.config_from_dict(json.loads(raw_freeze))
        )
        logging.info("visual freeze: %s", record)

    # Checkpoint mirroring. Installed before `run()` because it patches the
    # trainer's __init__ to add an on_save callback.
    raw_mirror = os.environ.get("SONATA_CHECKPOINT_MIRROR")
    if raw_mirror:
        import json

        from sonata_groot import checkpoint_mirror

        record = checkpoint_mirror.install(
            checkpoint_mirror.config_from_dict(json.loads(raw_mirror))
        )
        logging.info("checkpoint mirror: %s", record)

    # Transform audit, LAST of the pre-run steps: it resolves the pipeline that
    # will actually be built, so every patch that modifies it (us_augment) must
    # already be installed or the audit describes something else.
    raw_audit = os.environ.get("SONATA_TRANSFORM_AUDIT")
    if raw_audit:
        import json

        from sonata_groot import us_augment as _usa

        spec = json.loads(raw_audit)
        forbid = spec.get("forbid")
        record = _usa.audit_transforms(
            spec.get("params", {}),
            expected_count=spec.get("expected_count"),
            **({"forbid": tuple(forbid)} if forbid is not None else {}),
        )
        logging.info("transform audit: %d train transforms resolved",
                     record["n_train"])

    run(config)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "mode", choices=["stats", "temporal-stats", "train"],
    )
    parser.add_argument("--dataset-path", default=None)
    parser.add_argument("--config", default=None,
                        help="training config YAML (train mode)")
    parser.add_argument("--embodiment-config", action="append", default=None,
                        help="defaults to configs/embodiment.yaml; repeat once "
                             "per embodiment for a co-training run (train mode)")
    parser.add_argument("--include-splits", nargs="*", default=[])
    parser.add_argument("--exclude-splits", nargs="*", default=[])
    parser.add_argument("--stats-num-workers", type=int, default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    # Before any GR00T-H import, so Triton can link libcuda whenever it is
    # triggered (DeepSpeed ops, torch.compile, the trainer's unwrap probe).
    ensure_libcuda_linkable()

    if args.mode == "train":
        assert args.config, "train mode needs --config"
        return mode_train(args)

    assert args.dataset_path, f"{args.mode} mode needs --dataset-path"
    return mode_stats(args) if args.mode == "stats" else mode_temporal_stats(args)


if __name__ == "__main__":
    sys.exit(main())
