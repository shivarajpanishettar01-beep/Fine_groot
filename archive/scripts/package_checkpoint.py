#!/usr/bin/env python
"""Freeze a chosen checkpoint into checkpoints/best/ for Project 2.

Copies the model weights and the artifacts Project 2 needs to load them
independently -- normalisation statistics, modality config -- and writes a
MANIFEST.json carrying the frozen observation/action contract, weight hashes,
provenance, and the eval metrics of the run that justified the choice.

    python scripts/package_checkpoint.py \
        --checkpoint runs/sonata-vision-only/checkpoint-20000 \
        --dataset $SONATA_ROOT/Ultrasound/.../sonata_all \
        --eval-run runs/eval/checkpoint-20000 --split val \
        --out checkpoints/best --name sonata-vision-only-20000

Do this only for a checkpoint chosen on the VALIDATION split (see
compare_experiments.py). Project 2 must never depend on an ambiguous
`checkpoint-17000` path without this manifest.
"""

from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import json
import shutil
from pathlib import Path
import sys

from sonata_groot import contract as C
from sonata_groot import experiments as X


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, help="source checkpoint directory")
    ap.add_argument("--dataset", default=None,
                    help="dataset subset root, to copy meta/temporal_stats.json + modality.json")
    ap.add_argument("--eval-run", default=None,
                    help="the eval run dir whose metrics justify this checkpoint")
    ap.add_argument("--split", default="val",
                    help="which split's metrics to record (selection is on val)")
    ap.add_argument("--out", default="checkpoints/best")
    ap.add_argument("--name", default=None)
    ap.add_argument("--copy-weights", action="store_true",
                    help="copy weight files too (large); default records hashes only")
    args = ap.parse_args()

    ckpt = Path(args.checkpoint)
    if not ckpt.exists():
        print(f"error: checkpoint {ckpt} does not exist", file=sys.stderr)
        return 2
    weights = C.weight_files(ckpt)
    if not weights:
        print(f"error: no .safetensors/.bin weights under {ckpt}", file=sys.stderr)
        return 2

    out = Path(args.out) / (args.name or ckpt.name)
    out.mkdir(parents=True, exist_ok=True)

    provenance = X.read_run_provenance(args.eval_run) if args.eval_run else {}
    eval_metrics = (X.read_run_metrics(args.eval_run, args.split)
                    if args.eval_run else {})
    dataset_identity = {}
    if args.dataset:
        ds = Path(args.dataset)
        info = ds / "meta" / "info.json"
        if info.exists():
            meta = json.loads(info.read_text())
            dataset_identity = {k: meta.get(k) for k in
                                ("total_episodes", "total_frames", "fps", "splits")}
        for name in ("temporal_stats.json", "stats.json", "modality.json"):
            src = ds / "meta" / name
            if src.exists():
                shutil.copy2(src, out / name)

    if args.copy_weights:
        for w in weights:
            shutil.copy2(w, out / w.name)
        for extra in ("config.json", "experiment_cfg", "train_config.yaml"):
            src = ckpt / extra
            if src.exists():
                (shutil.copytree if src.is_dir() else shutil.copy2)(
                    src, out / extra, dirs_exist_ok=True) if src.is_dir() else \
                    shutil.copy2(src, out / extra)

    manifest = C.build_checkpoint_manifest(
        ckpt, provenance=provenance, eval_metrics=eval_metrics,
        dataset_identity=dataset_identity,
    )
    manifest["packaged_weights_copied"] = bool(args.copy_weights)
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=2))
    (out / "OBSERVATION_SPEC.json").write_text(json.dumps(C.OBSERVATION_SPEC, indent=2))
    (out / "ACTION_SPEC.json").write_text(json.dumps(C.ACTION_SPEC, indent=2))

    print(f"packaged checkpoint -> {out}")
    print(f"  weights: {[w.name for w in weights]} "
          f"({'copied' if args.copy_weights else 'hashed, not copied'})")
    if eval_metrics:
        print(f"  {args.split} trans MAE: {eval_metrics.get('trans_mae_mm')}")
    print(f"  wrote MANIFEST.json, OBSERVATION_SPEC.json, ACTION_SPEC.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
