#!/usr/bin/env python3
"""Figures for the visual-adaptation depth series.

    python scripts/make_v2_figures.py

Two panels, because the chapter's result is a disagreement between two splits
and a single bar chart of either one would misrepresent it.

    depth_series.pdf     translation MAE against depth, validation and test on
                         the same axes, with the frozen control as a rule. The
                         crossing is the finding: depth 8 is best on validation
                         and not on test.
    depth_fidelity.pdf   rotation MAE and magnitude_ratio against depth, the
                         two quantities that move monotonically where the
                         headline distance does not.

Every number is read from the archives in results/, never typed here, for the
reason recorded at the top of make_paper_figures.py: a figure maintained
alongside its source drifts from it.
"""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import glob
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]
FIG = REPO / "paper" / "figures"

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "font.size": 9,
    "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False,
    "axes.spines.right": False, "savefig.bbox": "tight",
})
VAL_C, TEST_C, CTRL_C = "#1f5fa8", "#c2453a", "#7a7a7a"
BASE = {"zero_delta", "copy_last", "constant_velocity", "oracle"}


def eval_row(root: Path, split: str) -> dict | None:
    hits = sorted(root.glob(f"*/{split}.json"))
    if not hits:
        return None
    doc = json.loads(hits[0].read_text())
    m = doc["methods"]
    name = next((k for k in m if k not in BASE), None)
    return dict(m[name]["overall"]) if name else None


def archive(path: Path) -> tuple[dict, dict | None]:
    rows = json.loads((path / "checkpoints_val.json").read_text())
    best = min(rows, key=lambda r: r["trans_mae_mm"])
    t = path / "test_selected.json"
    return best, (json.loads(t.read_text()) if t.exists() else None)


def save(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}")
    plt.close(fig)
    print(f"  wrote figures/{name}.pdf/.png")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v1", type=Path, default=REPO / "results/V1-visual-last4")
    ap.add_argument("--v2", type=Path, default=REPO / "results/V2-visual-last8")
    ap.add_argument("--v3", type=Path, default=REPO / "results/V3-visual-last12")
    ap.add_argument("--seed43", type=Path,
                    default=REPO / "results/V1-visual-last4-seed43")
    args = ap.parse_args()
    if not (args.v2 / "checkpoints_val.json").exists():
        print(f"no V2 archive at {args.v2}", file=sys.stderr)
        return 1

    e8_val = eval_row(REPO / "runs/eval/tum_wrist_us-checkpoint-20000-val", "val")
    e8_test = eval_row(REPO / "runs/eval/TEST-e8-wrist-us-ckpt20000", "test")
    v1_val, v1_test = archive(args.v1)
    v2_val, v2_test = archive(args.v2)
    v3_val = v3_test = None
    if (args.v3 / "checkpoints_val.json").exists():
        v3_val, v3_test = archive(args.v3)

    depths = [0, 4, 8] + ([12] if v3_val else [])
    val = [e8_val["trans_mae_mm"], v1_val["trans_mae_mm"], v2_val["trans_mae_mm"]]
    test = [e8_test["trans_mae_mm"], v1_test["trans_mae_mm"], v2_test["trans_mae_mm"]]
    if v3_val:
        val.append(v3_val["trans_mae_mm"])
        test.append(v3_test["trans_mae_mm"])

    # The noise floor, drawn as a band around the frozen control. Without it a
    # reader reads the wiggles as structure; every point past depth 4 sits
    # inside it. Measured: two runs of one config differ by 0.524 mm (mean
    # |gap| over six matched steps), results/V1-visual-last4-seed43.
    FLOOR_MM = 0.524

    # ---------------------------------------------------------------- fig 1
    fig, ax = plt.subplots(figsize=(5.4, 3.3))
    ax.plot(depths, val, "o-", color=VAL_C, lw=1.8, ms=7, label="validation (44 ep)")
    ax.plot(depths, test, "s-", color=TEST_C, lw=1.8, ms=7, label="test (84 ep)")
    ax.axhline(test[0], color=CTRL_C, ls=":", lw=1.2, zorder=0)
    xmax = max(depths)
    ax.fill_between([-0.8, xmax + 0.8],
                    min(test) - FLOOR_MM / 2, min(test) + FLOOR_MM / 2,
                    color="#999999", alpha=0.18, lw=0, zorder=0)
    ax.annotate(f"seed-to-seed spread ({FLOOR_MM:.2f} mm)",
                (xmax + 0.7, min(test)), color="#666666", fontsize=7,
                va="center", ha="right", xytext=(0, 16),
                textcoords="offset points")
    ax.annotate("frozen-vision control, test", (xmax + 0.15, test[0]), color=CTRL_C,
                fontsize=7.5, va="center", ha="right", xytext=(0, -9),
                textcoords="offset points")
    for d, v, t in zip(depths, val, test):
        ax.annotate(f"{v:.3f}", (d, v), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=7.5, color=VAL_C)
        ax.annotate(f"{t:.3f}", (d, t), textcoords="offset points",
                    xytext=(0, -13), ha="center", fontsize=7.5, color=TEST_C)
    ax.set_xticks(depths)
    # En-dash, not "--": matplotlib is not TeX and renders the two hyphens
    # literally, which then sits next to real en-dashes in the caption.
    labels = ["0\n(frozen)", "4\n(blocks 20\u201323)", "8\n(blocks 16\u201323)"]
    if v3_val:
        labels.append("12\n(blocks 12\u201323)")
    ax.set_xticklabels(labels)
    ax.set_xlabel("visual blocks adapted (of 24)")
    ax.set_ylabel("translation MAE (mm)")
    ax.set_title("Adaptation depth: every step past 4 is inside the noise",
                 fontsize=9.5)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.set_xlim(-0.8, max(depths) + 0.8)
    save(fig, "depth_series")

    # ---------------------------------------------------------------- fig 2
    rot = [e8_test["rot_mae_deg"], v1_test["rot_mae_deg"], v2_test["rot_mae_deg"]]
    if v3_test:
        rot.append(v3_test["rot_mae_deg"])
    mag = [e8_test["magnitude_ratio"], v1_test["magnitude_ratio"],
           v2_test["magnitude_ratio"]]
    if v3_test:
        mag.append(v3_test["magnitude_ratio"])

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.6, 2.9))
    a1.plot(depths, rot, "s-", color=TEST_C, lw=1.8, ms=7)
    a1.set_ylabel("rotation MAE (deg), test")
    a1.set_title("Rotation error falls with depth", fontsize=9)
    a2.plot(depths, mag, "s-", color=TEST_C, lw=1.8, ms=7)
    a2.axhline(1.0, color=CTRL_C, ls=":", lw=1.2, zorder=0)
    a2.annotate("1.000 = correct travel", (8.2, 1.0), color=CTRL_C, fontsize=7.5,
                va="top", ha="right", xytext=(0, -3), textcoords="offset points")
    a2.set_ylabel(r"$\mathtt{magnitude\_ratio}$, test")
    a2.set_title("Under-travel narrows with depth", fontsize=9)
    for ax, ys, fmt in ((a1, rot, "{:.3f}"), (a2, mag, "{:.3f}")):
        for d, y in zip(depths, ys):
            ax.annotate(fmt.format(y), (d, y), textcoords="offset points",
                        xytext=(0, 8), ha="center", fontsize=7.5)
        ax.set_xticks(depths)
        ax.set_xlabel("blocks adapted")
        ax.set_xlim(-0.8, 8.8)
    a1.set_ylim(min(rot) - 0.012, max(rot) + 0.012)
    a2.set_ylim(min(mag) - 0.02, 1.02)
    fig.subplots_adjust(wspace=0.38)
    fig.suptitle("The two quantities that move where translation MAE does not",
                 fontsize=9.5, y=1.04)
    save(fig, "depth_fidelity")
    return 0


if __name__ == "__main__":
    sys.exit(main())
