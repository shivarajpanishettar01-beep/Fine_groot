#!/usr/bin/env python
"""Prune a training run to its best validation checkpoint. Dry-run by default.

Validation scores come either from an explicit JSON, or by scanning eval run
directories that were produced with `run_eval.py --splits val` (one per
checkpoint). A checkpoint with no val score is KEPT, never guessed.

    # score each checkpoint on val first (workstation):
    for c in runs/cotrain-.../checkpoint-*; do
      python scripts/run_eval.py --model "$c" --splits val \
        --output-dir runs/eval/$(basename "$c")-val
    done

    # preview what would be deleted (keeps best + latest):
    python scripts/prune_checkpoints.py --run runs/cotrain-... \
        --eval-root runs/eval --eval-suffix=-val

    # actually delete the worse ones:
    python scripts/prune_checkpoints.py --run runs/cotrain-... \
        --eval-root runs/eval --eval-suffix=-val --apply

    # keep the top TWO by validation and nothing else:
    python scripts/prune_checkpoints.py --run runs/V1-visual-last4 \
        --eval-root runs/eval --eval-suffix=-val \
        --keep-best 2 --keep-last 0 --apply --strip-optimizer

Alternatively pass scores directly:
    --scores-json '{"1000": 12.3, "2000": 9.8, "3000": 10.1}'
"""

from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import json
import logging
from pathlib import Path
import re
import sys

from sonata_groot import checkpoints as C


def _scores_from_eval_root(run_dir: Path, eval_root: Path, suffix: str,
                           metric_key: str) -> dict[int, float]:
    """Map checkpoint step -> val metric by matching eval dirs to checkpoints.

    Looks for `<eval_root>/checkpoint-<step><suffix>/val.json` and reads the
    learned method's `metric_key` from it.
    """
    scores: dict[int, float] = {}
    for step in C.find_checkpoints(run_dir):
        val = eval_root / f"checkpoint-{step}{suffix}" / "val.json"
        if not val.exists():
            continue
        data = json.loads(val.read_text())
        methods = data.get("methods", {})
        model = [m for m in methods
                 if m not in ("zero_delta", "copy_last", "constant_velocity", "oracle")]
        if model:
            scores[step] = float(methods[model[-1]]["overall"][metric_key])
    return scores


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="training output dir with checkpoint-*")
    ap.add_argument("--scores-json", default=None,
                    help='JSON mapping step->val metric, e.g. {"2000": 9.8}')
    ap.add_argument("--eval-root", default=None,
                    help="dir of per-checkpoint val eval runs")
    ap.add_argument("--eval-suffix", default="-val",
                    help="suffix on eval dir names after checkpoint-<step>")
    ap.add_argument("--metric-key", default="trans_mae_mm")
    ap.add_argument("--higher-better", action="store_true",
                    help="metric where larger is better (default: lower)")
    ap.add_argument("--keep-best", type=int, default=1,
                    help="keep the N best-scoring checkpoints (default 1). "
                         "--keep-best 2 keeps the runner-up: on a 2,000-step "
                         "save schedule the top two are often inside the "
                         "run-to-run noise floor of each other.")
    ap.add_argument("--keep-last", type=int, default=1,
                    help="also keep the N most recent checkpoints (default 1). "
                         "--keep-last 0 keeps ONLY the best N, which means the "
                         "run can no longer be resumed unless the latest step "
                         "happens to be among them.")
    ap.add_argument("--protect", type=int, nargs="*", default=[],
                    help="checkpoint steps to never delete")
    ap.add_argument("--apply", action="store_true", help="actually delete (default: dry-run)")
    ap.add_argument("--strip-latest", action="store_true",
                    help="also strip the MOST RECENT checkpoint, which "
                         "--strip-optimizer protects by default so a run never "
                         "silently becomes unresumable. Pass this only for a "
                         "finished arm you will never resume -- a scored "
                         "control, say. It cannot be undone without retraining.")
    ap.add_argument("--strip-optimizer", action="store_true",
                    help="also drop resume-only state (~17 of 23 GB) from the "
                         "checkpoints that are KEPT, except the most recent one "
                         "which stays resumable. Stripped checkpoints can still "
                         "be evaluated and packaged, but not trained further.")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    run = Path(args.run)
    scores: dict[int, float] = {}
    if args.scores_json:
        raw = json.loads(args.scores_json)
        scores = {int(re.sub(r"\D", "", str(k)) or k): float(v) for k, v in raw.items()}
    elif args.eval_root:
        scores = _scores_from_eval_root(run, Path(args.eval_root), args.eval_suffix,
                                        args.metric_key)

    if not scores:
        print("WARNING: no val scores found — every checkpoint is kept "
              "(nothing to delete without knowing which is better).",
              file=sys.stderr)

    report = C.prune(
        run, scores, lower_is_better=not args.higher_better,
        keep_best=args.keep_best, keep_last=args.keep_last,
        protect=tuple(args.protect), apply=args.apply,
    )
    print(json.dumps(report.to_dict(), indent=2))
    if report.best_step is not None:
        print(f"\nbest: checkpoint-{report.best_step} "
              f"({args.metric_key}={report.best_score})")
    if len(report.kept_best) > 1:
        ranked = ", ".join(
            f"checkpoint-{s} ({scores[s]})" for s in
            sorted(report.kept_best, key=lambda s: scores[s],
                   reverse=args.higher_better)
        )
        print(f"top {len(report.kept_best)} kept: {ranked}")
    if report.dry_run and report.deleted:
        print(f"dry-run: would delete {len(report.deleted)} checkpoint(s); "
              f"re-run with --apply to remove them.")

    if args.strip_optimizer:
        ckpts = C.find_checkpoints(run)
        latest = max(ckpts) if ckpts else None
        total_gb = 0.0
        if args.strip_latest:
            print(f"\n--strip-optimizer --strip-latest (NOTHING stays resumable "
                  f"in {run}):")
        else:
            print(f"\n--strip-optimizer (keeping checkpoint-{latest} resumable):")
        for step in report.kept:
            if step == latest and not args.strip_latest:
                print(f"  checkpoint-{step}: skipped (most recent, stays "
                      f"resumable; --strip-latest overrides)")
                continue
            r = C.strip_optimizer(ckpts[step], apply=args.apply)
            total_gb += r["freed_gb"]
            verb = "freed" if args.apply else "would free"
            print(f"  checkpoint-{step}: {verb} {r['freed_gb']} GB "
                  f"(removing {r['removed'] or 'nothing'})")
        print(f"  total {'freed' if args.apply else 'recoverable'}: {total_gb:.1f} GB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
