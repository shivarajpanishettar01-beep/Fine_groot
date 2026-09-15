#!/usr/bin/env python
"""Error-analysis pipeline over a finished evaluation run (Phase 3/4).

Reads only the per-episode arrays a run already wrote -- no dataset, GPU, or
GR00T-H -- and answers *where and why* the model makes its largest
action-prediction errors. Writes a machine-readable JSON, a short markdown
summary, and the error-analysis figures.

    python scripts/analyze_errors.py --run runs/eval/checkpoint-17000-all \
        --split test --method groot_h

Output lands in <run>/error_analysis/<split>/ :
    summary.json      horizon curve, failure buckets, correlations, action dist
    report.md         the same, human-readable
    figures/          horizon_breakdown, error_distribution, action_distribution
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sonata_groot import error_analysis as EA  # noqa: E402
from sonata_groot import visualization as V  # noqa: E402


def _report_md(run: str, split: str, method: str, summary: dict) -> str:
    hc = summary["horizon_curve"]
    L = [f"# Error analysis -- {method} on {split}",
         "", f"Run: `{run}`  ·  chunks: {summary['n_chunks']}", "",
         "## Horizon error growth", "",
         "| step | ahead / s | trans MAE / mm | trans median / mm | rot MAE / deg |",
         "|---:|---:|---:|---:|---:|"]
    for p in EA.HORIZON_PROBES:
        i = p - 1
        L.append(f"| {p} | {hc['ahead_s'][i]:.3f} | {hc['trans_mae_mm'][i]:.3f} "
                 f"| {hc['trans_median_mm'][i]:.3f} | {hc['rot_mae_deg'][i]:.3f} |")
    growth = hc["trans_mae_mm"][-1] / max(hc["trans_mae_mm"][0], 1e-9)
    L += ["", f"Translation error grows **{growth:.1f}×** from t+1 to t+{len(hc['step'])}.",
          "", "## Failure buckets (per chunk, translation MAE)", "",
          "| bucket | n | mean / mm | dominant phase |", "|---|---:|---:|---|"]
    for b in summary["failure_buckets"]:
        L.append(f"| {b['name']} | {b['n']} | {b['mean_metric']:.2f} | "
                 f"{b['dominant_phase']} |")
    cor = summary["correlations"]
    L += ["", "## Where the error concentrates", ""]
    if cor.get("by_phase"):
        L.append("By phase (mean trans MAE / mm): " +
                 ", ".join(f"{d['phase']} {d['mean']:.1f} (n={d['n']})"
                           for d in cor["by_phase"]))
    if cor.get("continuous"):
        L.append("")
        for k, v in cor["continuous"].items():
            L.append(f"- error vs `{k}`: Spearman {v['spearman']:.2f}, "
                     f"Pearson {v['pearson']:.2f}")
    if cor.get("axis_share"):
        a = cor["axis_share"]
        L.append(f"- per-axis mean abs error / mm: x {a['x']:.2f}, y {a['y']:.2f}, "
                 f"z {a['z']:.2f}")
    ad = summary["action_distribution"]
    L += ["", "## Ground-truth action distribution", "",
          f"- per-step |translation|: median {ad['step_translation_mm']['p50']:.3f} mm, "
          f"p95 {ad['step_translation_mm']['p95']:.2f} mm, "
          f"p99 {ad['step_translation_mm']['p99']:.2f} mm",
          f"- {ad['fraction_below_0.354mm']:.0%} of steps below the 0.354 mm median "
          f"({ad['fraction_below_0.1mm']:.0%} below 0.1 mm)"]
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--method", default="groot_h")
    ap.add_argument("--reference", default="copy_last")
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(levelname)s %(message)s")

    run, split, method = Path(args.run), args.split, args.method
    out = Path(args.out) if args.out else run / "error_analysis" / split
    out.mkdir(parents=True, exist_ok=True)

    df = EA.chunk_records(run, split, method)
    hc = EA.horizon_curve(run, split, method)
    buckets = EA.failure_buckets(df, metric="trans_mae_mm", group="chunk")
    summary = {
        "run": str(run), "split": split, "method": method,
        "n_chunks": int(len(df)),
        "reproduced_aggregate": EA.reproduce_aggregate(run, split, method),
        "horizon_curve": {k: (v.tolist() if hasattr(v, "tolist") else v)
                          for k, v in hc.items()},
        "failure_buckets": [
            {"name": b.name, "n": b.n, "mean_metric": b.mean_metric,
             "dominant_phase": (b.rows["phase"].value_counts().idxmax()
                                if "phase" in b.rows and len(b.rows) else ""),
             "episodes": sorted(set(int(e) for e in b.rows["episode_index"]))[:20]}
            for b in buckets
        ],
        "correlations": EA.correlate(df, metric="trans_mae_mm"),
        "action_distribution": EA.action_distribution(run, split),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    (out / "report.md").write_text(_report_md(str(run), split, method, summary))

    figs = []
    if not args.no_figures:
        fdir = out / "figures"
        fdir.mkdir(exist_ok=True)
        figs = [
            V.plot_horizon_breakdown(run, split, fdir / "horizon_breakdown.png",
                                     method=method),
            V.plot_error_distribution(run, split, fdir / "error_distribution.png",
                                      method=method, reference=args.reference),
            V.plot_action_distribution(run, split, fdir / "action_distribution.png"),
        ]

    print(f"wrote error analysis to {out}")
    print(f"  summary.json, report.md" + (f", {len(figs)} figures" if figs else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
