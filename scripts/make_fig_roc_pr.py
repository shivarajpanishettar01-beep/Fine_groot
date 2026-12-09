#!/usr/bin/env python
"""Fig 4: ROC and PR curves, branch view, S1->S2, every method with scores. PR panel is the main one (bold).
Reads results/scores/*.parquet -> results/figures/fig_roc_pr.pdf. Methods without scores are listed, not drawn."""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from bifdet.utils.io import FIGURES, SCORES, score_name

METHODS = [("time_only_frac", "Time-only control", "k", "--"), ("pixels", "Raw pixels", "C7", "-"),
           ("raw_cnn", "Raw-pixel CNN", "C5", "-"), ("bifurc_like", "BIFURC-like", "C4", "-"),
           ("groot_frozen_bmode", "Frozen GR00T-H", "C0", "-"), ("groot_action_ft_s43_us", "Action-FT (neg. ctrl)", "C3", ":"),
           ("groot_lora", "LoRA GR00T-H (ours)", "C2", "-"), ("act_encoder", "ACT", "C1", "-"),
           ("diffusion_encoder", "Diffusion", "C8", "-")]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="branch_view")
    ap.add_argument("--split", default="s1_to_s2")
    a = ap.parse_args()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 4))
    missing = []
    for m, lab, col, ls in METHODS:
        p = SCORES / f"{score_name(m, a.task, a.split)}.parquet"
        if not p.exists():
            missing.append(m)
            continue
        d = pd.read_parquet(p)
        y, s = d["label"], d["score"]
        fpr, tpr, _ = roc_curve(y, s)
        pr, rc, _ = precision_recall_curve(y, s)
        ax1.plot(fpr, tpr, color=col, ls=ls, label=f"{lab} ({roc_auc_score(y, s):.2f})")
        ax2.plot(rc, pr, color=col, ls=ls, lw=2, label=f"{lab} ({average_precision_score(y, s):.2f})")
    ax1.plot([0, 1], [0, 1], color="0.8", lw=0.8)
    ax1.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC (AUROC)")
    ax2.set(xlabel="Recall", ylabel="Precision", title="Precision-recall (AUPRC)")
    for ax in (ax1, ax2):
        ax.legend(fontsize=7, loc="lower right" if ax is ax1 else "upper right")
    fig.suptitle(f"Branch view, {a.split.replace('_', ' ')}: thresholds never chosen on the test session", fontsize=9)
    fig.tight_layout()
    FIGURES.mkdir(parents=True, exist_ok=True)
    out = FIGURES / "fig_roc_pr.pdf"
    fig.savefig(out)
    print(out, "not drawn (no scores yet):", missing)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
