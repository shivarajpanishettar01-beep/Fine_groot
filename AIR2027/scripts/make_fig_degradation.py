#!/usr/bin/env python
"""Fig 6: cross-session degradation. Per method: AUROC when the test episodes come from the SAME session as
training (leave-one-episode-out inside S2, the larger session) vs a NEW session (S1->S2 / S2->S1 mean).
Reads results/metrics/*.json for the new-session bars and computes the other-episode bars with the same head
(eval/protocol.loeo_scores). -> results/figures/fig_degradation.pdf"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from bifdet import methods as M
from bifdet.data.labels import task_frames
from bifdet.data.splits import SESSIONS
from bifdet.eval.protocol import loeo_scores
from bifdet.utils.io import FIGURES, LABELS, RESULTS, MissingResult, pilot_only, read_json, score_name, write_json

ROWS = [("time_only_frac", "Time-only"), ("pixels", "Raw pixels"), ("bifurc_like", "BIFURC-like"),
        ("groot_frozen_bmode", "Frozen GR00T-H"), ("groot_action_ft_s43_us", "Action-FT"), ("groot_lora", "LoRA (ours)")]


def main() -> int:
    pilot_only("make_fig_degradation.py")
    lab = pd.read_parquet(LABELS / "frames.parquet")
    rows = task_frames(lab, "branch_view")
    s2 = rows[rows["session"] == SESSIONS["S2"]]
    names, same, new, out = [], [], [], {}
    for m, label in ROWS:
        try:
            nv = [read_json(RESULTS / "metrics" / f"{score_name(m, 'branch_view', sp)}.json")["auroc"]
                  for sp in ("s1_to_s2", "s2_to_s1")]
            meth = M.get(m)
            x = M.load(meth, lab, "branch_view", "s1_to_s2")[s2.index.to_numpy()]
        except MissingResult as e:
            print(f"SKIP {m}: {e}")
            continue
        p, ok = loeo_scores(M.head_with_seed(meth, 0), x, s2["label"].to_numpy(), s2["episode"].to_numpy())
        so = float(roc_auc_score(s2["label"].to_numpy()[ok], p[ok]))
        names.append(label)
        same.append(so)
        new.append(float(np.mean(nv)))
        out[m] = {"other_episode_same_session": so, "new_session_mean": new[-1], "new_session": nv}
    write_json(RESULTS / "degradation.json", out)
    i = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.bar(i - 0.2, same, 0.4, label="other episode, same session (S2 LOEO)")
    ax.bar(i + 0.2, new, 0.4, label="new session (mean of both directions)")
    ax.axhline(0.5, color="0.5", lw=0.8, ls="--")
    ax.set_xticks(i, names, fontsize=8)
    ax.set(ylabel="branch-view AUROC", ylim=(0, 1))
    ax.legend(fontsize=7)
    fig.tight_layout()
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "fig_degradation.pdf")
    print(FIGURES / "fig_degradation.pdf", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
