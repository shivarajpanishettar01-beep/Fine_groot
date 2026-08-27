#!/usr/bin/env python3
"""Zero-shot GR00T-H on SonATA. A documented floor, not a prediction.

Why run it at all, given that it is expected to be noise:

The GR00T-H repository registers `TUM_SONATA_FRANKA` and reserves projector
index 7 for it, but the released checkpoint's own recipe
(`open_h/gr00t_h_config.yaml`) trains on 14 embodiments and SonATA is not one
of them. So the slot exists and the weights in it are very likely at
initialisation. NVIDIA say as much in `open_h/docs/overview.md`: the expected
workflow is to finetune from GR00T-H, and "zero-shot deployment on new
embodiments or tasks is unlikely to produce usable results".

Running it once anyway gives the fine-tuned model something to be better than
that is not a hand-written baseline, and it catches wiring errors -- a
misconfigured stream order or a wrong action width shows up here, cheaply,
before a 20,000-step run.

    python scripts/run_zeroshot.py
    python scripts/run_zeroshot.py --max-samples 500     # quick wiring check

The output is written under runs/eval/zeroshot/ and should be reported as a
floor, labelled as untrained.
"""

from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import logging
import sys

from sonata_groot.embodiment import checkpoint_report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=None,
                        help="defaults to configs/embodiment.yaml:base_model")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--stride", type=int, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--root", default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    from sonata_groot import runconfig as R

    configs = R.load_all_configs()
    model = args.model or configs["embodiment"].base_model

    print(f"checkpoint: {model}")
    report = checkpoint_report(model)
    for key, value in report.items():
        print(f"  {key:>28}: {value}")
    print()

    if not report["in_release_training_mix"]:
        print(
            "This embodiment is not in the released checkpoint's training mix.\n"
            "Whatever comes out below is an untrained projector's output.\n"
            "Report it as a floor. Do not describe it as a prediction.\n"
        )

    argv = [
        "run_eval.py",
        "--model", model,
        "--model-name", "groot_h_zeroshot",
        "--output-dir", "runs/eval",
        "--device", args.device,
    ]
    if args.max_samples is not None:
        argv += ["--max-samples", str(args.max_samples)]
    if args.stride is not None:
        argv += ["--stride", str(args.stride)]
    if args.root:
        argv += ["--root", args.root]

    sys.argv = argv
    import run_eval

    return run_eval.main()


if __name__ == "__main__":
    sys.exit(main())
