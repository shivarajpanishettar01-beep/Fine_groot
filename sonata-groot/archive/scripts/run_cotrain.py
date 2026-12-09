#!/usr/bin/env python
"""Build (and optionally launch) a TUM+HKBU ultrasound-only co-training run.

Reads a co-training spec (configs/cotrain_tum_hkbu.yaml), builds the multi-
dataset GR00T-H training config, writes it into the output dir, and prints the
exact per-dataset prepare commands and the torchrun train command (which
registers BOTH embodiments). Config building runs anywhere; the prepare/train
steps need the GPU workstation.

    python scripts/run_cotrain.py --dry-run          # build config + print commands
    python scripts/run_cotrain.py                     # write config (still prints)
    python scripts/run_cotrain.py --execute           # write config, then run it all
"""

from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import os
import shlex
import sys
from pathlib import Path

import yaml

from sonata_groot import embodiment as Emb
from sonata_groot import runconfig as R
from sonata_groot import train as T


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", default="configs/cotrain_tum_hkbu.yaml")
    ap.add_argument("--execute", action="store_true",
                    help="run the prepare commands and then training, instead "
                         "of only printing them. Stats are regenerated per "
                         "dataset under that dataset's OWN embodiment config -- "
                         "TUM's existing stats were built under the default "
                         "embodiment and are not the ones this run needs.")
    ap.add_argument("--dry-run", action="store_true",
                    help="build and print without writing the config file")
    args = ap.parse_args()

    spec = yaml.safe_load(Path(args.spec).read_text())
    datasets = spec["datasets"]
    assert datasets, f"{args.spec} lists no datasets"

    train_cfg = dict(R.load_all_configs()["train"])
    train_cfg.update(spec.get("train_overrides") or {})
    output_dir = Path(spec.get("output_dir") or train_cfg.get("output_dir"))
    train_cfg["output_dir"] = str(output_dir)

    specs = []
    embodiment_paths = []
    for d in datasets:
        cfg = Emb.load_embodiment_config(d["embodiment_config"])
        # Expand ${SONATA_ROOT} and ~ so one spec works on both machines.
        d["dataset_path"] = os.path.expanduser(os.path.expandvars(d["dataset_path"]))
        assert "$" not in d["dataset_path"], (
            f"unresolved variable in dataset_path: {d['dataset_path']!r}. "
            f"Set SONATA_ROOT, or write an absolute path."
        )
        specs.append({"dataset_path": d["dataset_path"], "embodiment_cfg": cfg,
                      "mix_ratio": float(d.get("mix_ratio", 1.0))})
        embodiment_paths.append(d["embodiment_config"])

    config = T.build_multi_train_config(specs, train_cfg)

    print(f"co-training {len(specs)} embodiments:")
    for s in specs:
        c = s["embodiment_cfg"]
        print(f"  {c.tag:<20} streams={c.streams} rot={c.rotation_format} "
              f"horizon={c.action_horizon} mix={s['mix_ratio']} "
              f"path={s['dataset_path']}")

    if not args.dry_run:
        output_dir.mkdir(parents=True, exist_ok=True)
        T.write_train_config(config, output_dir / "train_config.yaml")
        print(f"\nwrote {output_dir / 'train_config.yaml'}")

    # The commands to run on the workstation.
    print("\n# 1) prepare stats per dataset (each with its own embodiment):")
    entry = T.entrypoint_path()
    prepare_cmds = []
    for d in datasets:
        for mode in ("stats", "temporal-stats"):
            prepare_cmds.append([
                sys.executable, str(entry), mode,
                "--dataset-path", d["dataset_path"],
                "--embodiment-config", d["embodiment_config"],
                "--include-splits", "train",
            ])
    for cmd in prepare_cmds:
        print("   " + shlex.join(cmd))

    print("\n# 2) launch co-training (registers BOTH embodiments):")
    argv = T.build_launch_argv(
        (output_dir / "train_config.yaml").resolve(),
        int(train_cfg.get("num_gpus", 1)),
        embodiment_configs=embodiment_paths,
    )
    print("   " + shlex.join(argv))

    if not args.execute:
        return 0
    if args.dry_run:
        print("\n--dry-run and --execute are contradictory; not running.")
        return 2

    # Provenance, the same three artefacts run_train.py writes and this path
    # never did: a console tee (the 40k cotrain left NO log -- the loss curve
    # survives only inside checkpoints' trainer_state.json), the environment
    # snapshot, and a runconfig.json per embodiment. Refuse to reuse a
    # directory that already holds checkpoints: save_total_limit rotates older
    # ones out, and a second run into the same directory deletes the first.
    import contextlib
    import logging

    if any(output_dir.glob("checkpoint-*")):
        print(f"\n!! {output_dir} already contains checkpoints; training here would "
              f"rotate them away. Change output_dir in {args.spec}.")
        return 3
    output_dir.mkdir(parents=True, exist_ok=True)
    with contextlib.ExitStack() as stack:
        stack.enter_context(R.tee_console(output_dir))
        logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
        R.snapshot_environment(output_dir)
        for s in specs:
            rc = R.capture(
                f"{output_dir.name}:{s['embodiment_cfg'].tag}",
                embodiment_cfg=s["embodiment_cfg"], train_cfg=train_cfg,
            )
            rc.save(output_dir / f"runconfig_{s['embodiment_cfg'].tag}.json")

        cwd = Path.cwd()
        for i, cmd in enumerate(prepare_cmds, 1):
            print(f"\n=== prepare {i}/{len(prepare_cmds)}")
            T._run_streaming(cmd, cwd=cwd, context={"stage": "cotrain_prepare"})
        print(f"\n=== training -> {output_dir}")
        T._run_streaming(argv, cwd=cwd, context={"stage": "cotrain_train"})
        print(f"\n=== done. checkpoints in {output_dir}")
        print("next: pick a checkpoint on val, then quote the headline at K=2")
        print("  ./scripts/eval_checkpoint.sh <step> hkbu_state --seed 0 --action-samples 1")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
