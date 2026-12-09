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
import contextlib
import json
import logging
from pathlib import Path
import sys

from sonata_groot import action_alignment as AL
from sonata_groot import modality as Mo
from sonata_groot import runconfig as R
from sonata_groot import train as T
from sonata_groot.dataset import SonataDataset


def _resolve_resume(args, output_dir: Path) -> Path | None:
    """The checkpoint to resume from, or None for a fresh run.

    --resume-from names one explicitly; --resume finds the highest-numbered
    `checkpoint-N` in the output directory. HF writes these as
    `checkpoint-<step>`, each a full training state (optimizer, scheduler,
    step, RNG), so resuming continues rather than restarting.
    """
    if args.resume_from:
        path = Path(args.resume_from).expanduser()
        assert path.exists(), f"--resume-from path does not exist: {path}"
        return path
    if not args.resume:
        return None

    output_dir = output_dir.expanduser()
    checkpoints = sorted(
        (p for p in output_dir.glob("checkpoint-*") if p.is_dir() and p.name[11:].isdigit()),
        key=lambda p: int(p.name.split("-")[1]),
    )
    if not checkpoints:
        raise SystemExit(
            f"--resume: no checkpoint-* directories in {output_dir}. "
            f"Nothing was saved yet (checkpoints are written every save_steps "
            f"steps), so start a fresh run without --resume. All prior setup -- "
            f"stats, splits, downloads -- is reused, so it is quick."
        )
    latest = checkpoints[-1]
    step = latest.name.split("-")[1]
    logging.info(
        "resuming from %s (step %s); %d checkpoint(s) on disk: %s",
        latest, step, len(checkpoints), ", ".join(p.name for p in checkpoints),
    )
    return latest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default=None, help="override the dataset root")
    parser.add_argument("--config-dir", default=None,
                        help="directory holding dataset/embodiment/train/eval "
                             "yaml (default: configs/). Use a profile dir to run "
                             "a variant without overwriting the defaults.")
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
    parser.add_argument("--resume", action="store_true",
                        help="resume from the latest checkpoint in the output "
                             "directory (e.g. after a crash or power cut)")
    parser.add_argument("--resume-from", default=None,
                        help="resume from a specific checkpoint directory")
    parser.add_argument("--allow-dirty", action="store_true",
                        help="launch without committing the working tree. The "
                             "run records a -dirty SHA, which names no "
                             "recoverable state -- this project has already "
                             "shipped a headline number reproducible only by "
                             "retraining. Use only for throwaway runs.")
    args = parser.parse_args()

    configs = R.load_all_configs(args.config_dir)
    dataset_cfg = configs["dataset"]
    embodiment_cfg = configs["embodiment"]
    train_cfg = dict(configs["train"])
    if args.root:
        dataset_cfg.root = args.root
    if args.output_dir:
        train_cfg["output_dir"] = args.output_dir

    output_dir = Path(train_cfg["output_dir"])
    # A real run tees its console and freezes the environment into the output
    # directory; a --dry-run only prints and must not create it.
    with contextlib.ExitStack() as stack:
        if not args.dry_run:
            output_dir.mkdir(parents=True, exist_ok=True)
            stack.enter_context(R.tee_console(output_dir))
        logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
        if not args.dry_run:
            R.snapshot_environment(output_dir)
            # Before anything is computed: make the tree recoverable. A run
            # launched from a dirty tree cannot be reproduced, and the fix is
            # cheaper here than at the point someone tries.
            head = R.ensure_committed(
                Path(__file__),
                message=f"Auto-commit at launch of {output_dir.name}",
                allow_dirty=args.allow_dirty,
            )
            if head:
                logging.info("source commit for this run: %s", head)
        return _run_train(args, configs, dataset_cfg, embodiment_cfg, train_cfg)


def _run_train(args, configs, dataset_cfg, embodiment_cfg, train_cfg) -> int:
    """The training driver, run inside the console tee so it is all logged."""
    resume = _resolve_resume(args, Path(train_cfg["output_dir"]))
    if resume:
        train_cfg["resume_from_checkpoint"] = str(resume)

    dataset = SonataDataset(dataset_cfg)
    dataset_path = dataset.subset_root

    # Name the embodiment config explicitly for both the stats stage and the
    # launcher. groot_entrypoint.py falls back to configs/embodiment.yaml when
    # it is passed none, so a --config-dir profile would otherwise be reported
    # in the summary above but never actually registered.
    embodiment_configs = [Path(configs["config_dir"]) / "embodiment.yaml"]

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
        # The default groups are TUM SonATA's (reference pose read from the action
        # column, no pose_delta). A UR teleop dataset needs the UR layout instead.
        info = json.loads((dataset_path / "meta" / "info.json").read_text())
        if str(info.get("robot_type", "")).startswith("ur7e_teleop"):
            Mo.write_modality_json(dataset_path, streams=info.get("image_streams", dataset_cfg.streams),
                                   state_groups=Mo.RIG_STATE_GROUPS,
                                   action_groups=Mo.RIG_ACTION_GROUPS)
        else:
            Mo.write_modality_json(dataset_path, streams=dataset_cfg.streams)
    Mo.verify_modality_json(dataset_path)
    # Refuse a profile whose action_alignment disagrees with what the parquet
    # actually stores (the one-step shift found in AUDIT_REPORT.md section D).
    detected = AL.check_alignment(embodiment_cfg.action_alignment, dataset_path)
    logging.info("action alignment: %s (verified against the parquet)", detected)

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
            embodiment_configs=embodiment_configs,
            dry_run=args.dry_run,
        )

    if args.prepare:
        print("statistics prepared; exiting before training as requested")
        return 0

    code = T.run_finetune(
        dataset_path, embodiment_cfg, train_cfg,
        run_config=run_config, root=args.groot_h_root,
        embodiment_configs=embodiment_configs, dry_run=args.dry_run,
    )
    T.log_peak_memory("training")
    return code


if __name__ == "__main__":
    sys.exit(main())
