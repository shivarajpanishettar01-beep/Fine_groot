#!/usr/bin/env python3
"""Fine-tune GR00T-H on the SonATA arm subset, vision-only.

    python scripts/run_train.py --dry-run     # print the config and command
    python scripts/run_train.py --prepare     # normalisation statistics only
    python scripts/run_train.py               # train

What this does, in order:

  1. writes `meta/modality.json` into the dataset if it is not already there;
  2. generates `meta/stats.json` and `meta/temporal_stats.json` unless they
     exist -- temporal stats depend on the action horizon, so changing the
     horizon requires regenerating them and this script says so;
  3. writes `runconfig.json` and `train_config.yaml` into the output directory
     *before* the first step;
  4. launches `gr00t/experiment/launch_train.py --load-config-path`, the same
     entry point NVIDIA used for the released checkpoint;
  5. on CUDA OOM, prints the full configuration and which knob to turn first.

Vision-only is expressed as `state_dropout_prob_per_embodiment: {tag: 1.0}`,
which is GR00T-H's own mechanism -- the released checkpoint was trained with it
set to 1.0 for all 14 surgical embodiments. It replaces the encoded state
features with a learned mask token, deterministically at inference.
"""

from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import logging
from pathlib import Path
import sys

from sonata_groot import modality as Mo
from sonata_groot import runconfig as R
from sonata_groot import train as T
from sonata_groot.dataset import SonataDataset


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default=None, help="override the dataset root")
    parser.add_argument("--groot-h-root", default=None,
                        help="the GR00T-H checkout; defaults to $GROOT_H_ROOT "
                             "or the installed package")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--prepare", action="store_true",
                        help="generate statistics and exit")
    parser.add_argument("--skip-prepare", action="store_true",
                        help="assume stats.json and temporal_stats.json are current")
    parser.add_argument("--force-stats", action="store_true",
                        help="regenerate statistics even if they exist")
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    configs = R.load_all_configs()
    dataset_cfg = configs["dataset"]
    embodiment_cfg = configs["embodiment"]
    train_cfg = dict(configs["train"])
    if args.root:
        dataset_cfg.root = args.root
    if args.output_dir:
        train_cfg["output_dir"] = args.output_dir

    dataset = SonataDataset(dataset_cfg)
    dataset_path = dataset.subset_root

    run_config = R.capture(
        Path(train_cfg["output_dir"]).name,
        dataset_cfg=dataset_cfg, embodiment_cfg=embodiment_cfg,
        train_cfg=train_cfg, eval_cfg=configs["eval"], dataset=dataset,
    )
    run_config.assert_consistent()
    print(run_config.summary())
    print()

    modality_path = dataset_path / "meta" / "modality.json"
    if not modality_path.exists():
        Mo.write_modality_json(dataset_path, streams=dataset_cfg.streams)
    Mo.verify_modality_json(dataset_path)

    meta = dataset_path / "meta"
    stats_present = (meta / "stats.json").exists() and (meta / "temporal_stats.json").exists()
    if stats_present and not args.force_stats:
        print(
            "stats.json and temporal_stats.json already exist.\n"
            "  Temporal statistics are computed per timestep of the action\n"
            f"  chunk and depend on the horizon ({embodiment_cfg.action_horizon}).\n"
            "  If you changed the horizon since they were generated, rerun with\n"
            "  --force-stats. Reusing stale ones miscalibrates every action.\n"
        )

    if not args.skip_prepare and (args.force_stats or not stats_present):
        T.prepare_dataset(
            dataset_path,
            embodiment_tag=embodiment_cfg.tag,
            base_model=embodiment_cfg.base_model,
            root=args.groot_h_root,
            include_splits=train_cfg.get("include_splits") or ("train",),
            dry_run=args.dry_run,
        )

    if args.prepare:
        print("statistics prepared; exiting before training as requested")
        return 0

    code = T.run_finetune(
        dataset_path, embodiment_cfg, train_cfg,
        run_config=run_config, root=args.groot_h_root, dry_run=args.dry_run,
    )
    T.log_peak_memory("training")
    return code


if __name__ == "__main__":
    sys.exit(main())
