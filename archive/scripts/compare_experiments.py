#!/usr/bin/env python
"""Compare every experiment in the registry and apply the selection rule.

Reads `experiments/registry.json`, pulls metrics + provenance back from each
executed run, prints a comparison table (headline metrics + the horizon probes
t+1 … t+50), and names the best *validation* candidate under the documented
selection criterion. NOT_EXECUTED experiments are listed with their plan so the
honest state of the study is visible in one place.

    python scripts/compare_experiments.py
    python scripts/compare_experiments.py --registry experiments/registry.json \
        --split test --out experiments/comparison.md

Selection is on the validation split by default and never on test -- see
`sonata_groot.experiments.select_best`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sonata_groot import experiments as X  # noqa: E402


def _table(entries, split: str) -> str:
    probes = [f"t+{p}" for p in X.HORIZON_PROBES]
    head = (["experiment", "status", "transMAE", "rotMAE", "endpoint", "sign"]
            + probes)
    widths = [26, 13, 9, 8, 9, 6] + [7] * len(probes)
    lines = ["".join(h.rjust(w) if i else h.ljust(w)
                     for i, (h, w) in enumerate(zip(head, widths)))]
    lines.append("-" * sum(widths))
    for e in entries:
        m = X.read_run_metrics(e.run_dir, split) if (e.status == "executed" and e.run_dir) else {}
        cells = [e.name[:25], e.status if e.status == "executed" else "NOT_EXEC"]
        if m:
            cells += [f"{m['trans_mae_mm']:.2f}", f"{m['rot_mae_deg']:.2f}",
                      f"{m['endpoint_drift_mm']:.2f}", f"{m['sign_agreement']:.3f}"]
            cells += [f"{m['horizon_probes'].get(p, float('nan')):.2f}" for p in probes]
        else:
            cells += ["-"] * (4 + len(probes))
        lines.append("".join(c.rjust(w) if i else c.ljust(w)
                             for i, (c, w) in enumerate(zip(cells, widths))))
    return "\n".join(lines)


def _markdown(entries, split, selection) -> str:
    probes = [f"t+{p}" for p in X.HORIZON_PROBES]
    L = [f"# Experiment comparison ({split} split)", "",
         "| experiment | status | role | trans MAE | rot MAE | endpoint | sign | "
         + " | ".join(probes) + " |",
         "|---|---|---|" + "---|" * (4 + len(probes) + 1)]
    for e in entries:
        m = X.read_run_metrics(e.run_dir, split) if (e.status == "executed" and e.run_dir) else {}
        if m:
            probe_cells = " | ".join(f"{m['horizon_probes'].get(p, float('nan')):.2f}"
                                     for p in probes)
            L.append(f"| {e.name} | {e.status} | {e.role} | {m['trans_mae_mm']:.2f} | "
                     f"{m['rot_mae_deg']:.2f} | {m['endpoint_drift_mm']:.2f} | "
                     f"{m['sign_agreement']:.3f} | {probe_cells} |")
        else:
            L.append(f"| {e.name} | {e.status} | {e.role} | " + " | ".join(["-"] *
                     (4 + len(probes))) + " |")
    L += ["", "## Selection", ""]
    if selection.get("selected"):
        L.append(f"**Selected (val split, min {selection['primary']}): "
                 f"`{selection['selected']}`** — {selection['primary']} = "
                 f"{selection[selection['primary']]:.3f} mm at `{selection['run_dir']}`.")
    else:
        L.append(f"**No selection.** {selection['reason']}")
    L += ["", "## Not-yet-executed experiments", ""]
    for e in entries:
        if e.status != "executed":
            note = f" — requires verification: {e.requires_verification}" if e.requires_verification else ""
            L.append(f"- **{e.name}** ({'GPU' if e.gpu_required else 'CPU'}): "
                     f"{e.description}{note}")
            if e.command:
                L.append(f"  - `{e.command}`")
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--registry", default="experiments/registry.json")
    ap.add_argument("--split", default="test",
                    help="split to tabulate (selection is always on val)")
    ap.add_argument("--out", default=None, help="write a markdown comparison here")
    args = ap.parse_args()

    entries = X.load_registry(args.registry)
    if not entries:
        print(f"registry {args.registry} is empty or missing.", file=sys.stderr)
        return 2

    selection = X.select_best(entries)
    print(_table(entries, args.split))
    print()
    if selection.get("selected"):
        print(f"SELECTED (val, min {selection['primary']}): {selection['selected']} "
              f"= {selection[selection['primary']]:.3f} mm")
    else:
        print(f"NO SELECTION: {selection['reason']}")

    out = Path(args.out) if args.out else Path(args.registry).parent / "comparison.md"
    out.write_text(_markdown(entries, args.split, selection))
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
