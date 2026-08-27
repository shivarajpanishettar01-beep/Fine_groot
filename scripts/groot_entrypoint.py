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
import logging
from pathlib import Path
import sys


def register_our_config(embodiment_config: str | None):
    """Override the auto-registered SonATA modality config with ours.

    Returns the loaded EmbodimentConfig so callers can read the tag.
    """
    from sonata_groot.embodiment import load_embodiment_config, register_config

    cfg = load_embodiment_config(embodiment_config)
    tag_value = register_config(cfg)
    horizon = int(cfg.action_horizon)

    from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS

    registered = max(MODALITY_CONFIGS[tag_value]["action"].delta_indices)
    assert registered == horizon, (
        f"registration did not take: {tag_value} still has horizon "
        f"{registered}, expected {horizon}"
    )
    logging.info(
        "registered %s with action horizon %d (delta_indices 1..%d)",
        tag_value, horizon, horizon,
    )
    return cfg


def mode_stats(args) -> int:
    """meta/stats.json and meta/relative_stats.json."""
    from gr00t.data.embodiment_tags import EmbodimentTag
    import gr00t.data.stats as stats

    cfg = register_our_config(args.embodiment_config)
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

    cfg = register_our_config(args.embodiment_config)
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
    """Fine-tuning, from the YAML written by sonata_groot.train."""
    from gr00t.configs.base_config import get_default_config
    from gr00t.experiment.experiment import run

    register_our_config(args.embodiment_config)

    config_path = Path(args.config)
    assert config_path.exists(), f"training config not found: {config_path}"

    # These three lines are launch_train.py's --load-config-path branch.
    config = get_default_config().load(config_path)
    config.load_config_path = None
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
    parser.add_argument("--embodiment-config", default=None,
                        help="defaults to configs/embodiment.yaml")
    parser.add_argument("--include-splits", nargs="*", default=[])
    parser.add_argument("--exclude-splits", nargs="*", default=[])
    parser.add_argument("--stats-num-workers", type=int, default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if args.mode == "train":
        assert args.config, "train mode needs --config"
        return mode_train(args)

    assert args.dataset_path, f"{args.mode} mode needs --dataset-path"
    return mode_stats(args) if args.mode == "stats" else mode_temporal_stats(args)


if __name__ == "__main__":
    sys.exit(main())
