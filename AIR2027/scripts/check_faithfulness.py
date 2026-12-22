#!/usr/bin/env python
"""Faithfulness check (AGENT_CONTEXT.md, migration steps 4-5). Run before any new claim.

    BIFDET_SSD_ROOT="/media/user/Extreme SSD1" python scripts/check_faithfulness.py

Re-scores the source paper's view-head rows with THIS repo's code (labels, split, shared logistic head,
protocol.run) on the source paper's cached features, and compares every held-out AUROC with
reference/run4_view_head_summary.json (rss27 RUN4, Run 1). Both split directions, both tasks, these rows:

| row here | source paper | features |
|---|---|---|
| groot_action_ft_s42/43/44 | ft_s42/43/44 ("fine-tuned"; 0.88 vein / 0.18 branch = mean of 3, S1->S2) | emb_all |
| groot_frozen | base | emb_all |
| pixels | pixels (view-head table: the shared logistic head on the 48x64 grid) | 48x64 grid, LR C=1 |
| pixels_pca | the earlier pixel pilot (reference/run4_bifurcation_visibility_summary.json) | 48x64 grid, PCA(30) + LR C=0.1 |
| time_only_frac | control "time alone" (0.87 branch, S1->S2) | frame / last frame |

Tolerance 0.005 AUROC (the source paper itself reproduced its pixel row only to 0.002, section 2 of its report).
Writes results/faithfulness.json; exits 1 if any row is off.
"""
from __future__ import annotations

import _bootstrap  # noqa: F401
import json
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from bifdet.backbones.base import CachedEncoder
from bifdet.baselines import pixels as PX
from bifdet.baselines.time_only import time_features
from bifdet.data.splits import named_split
from bifdet.eval import protocol
from bifdet.heads import logistic
from bifdet.utils.io import LABELS, REFERENCE, RESULTS, paths_config, pilot_only, read_json, write_json

TOL = 0.005
REF_SPLIT = {"s1_to_s2": "train_session_20261124_test_session_20261125",
             "s2_to_s1": "train_session_20261125_test_session_20261124"}
REF_TASK = {"vein_identity": "vein_type", "branch_view": "branch_view"}


def main() -> int:
    pilot_only("check_faithfulness.py")
    P = paths_config()
    lab = pd.read_parquet(LABELS / "frames.parquet")
    ref = read_json(REFERENCE / "run4_view_head_summary.json")["results"]

    feats: dict[str, tuple[np.ndarray, object, str]] = {}
    for s in (42, 43, 44):
        enc = CachedEncoder(P["run4_features"] / f"bif_B1_s{s}.npz", key="emb_all")
        feats[f"groot_action_ft_s{s}"] = (enc.aligned(lab), logistic.make_head, f"ft_s{s}")
    feats["groot_frozen"] = (CachedEncoder(P["run4_features"] / "base.npz", key="emb_all").aligned(lab),
                             logistic.make_head, "base")
    frames = np.concatenate([np.load(P["run4_pixel_frames"] / f"us_ep{e:02d}.npy")
                             for e in sorted(lab["episode"].unique())])
    if len(frames) != len(lab):
        raise SystemExit(f"pixel cache has {len(frames)} frames, labels {len(lab)}")
    feats["pixels"] = (PX.image_features(frames), logistic.make_head, "pixels")
    feats["pixels_pca"] = (PX.image_features(frames), PX.make_head, "pixels_pca")
    pilot = read_json(REFERENCE / "run4_bifurcation_visibility_summary.json")["results"]
    feats["time_only_frac"] = (time_features(lab, "frac"), logistic.make_head, None)

    rows, ok = [], True
    for split_name, ref_split in REF_SPLIT.items():
        split = named_split(lab, split_name)
        for task, ref_task in REF_TASK.items():
            for name, (x, head, ref_name) in feats.items():
                out = protocol.run(name, task, split, lab, x, head, write=False)
                a = float(roc_auc_score(out["label"], out["score"]))
                if ref_name is None:      # the control: reference is the 'time_in_episode' control of any feature row
                    want = ref["base"][ref_task][ref_split]["controls"]["time_in_episode"]
                elif ref_name == "pixels_pca":
                    want = pilot[ref_task][ref_split]["image_auroc"]
                else:
                    want = ref[ref_name][ref_task][ref_split]["auroc"]
                good = abs(a - want) <= TOL
                ok &= good
                rows.append({"split": split_name, "task": task, "row": name, "auroc": round(a, 4),
                             "reference": round(want, 4), "diff": round(a - want, 4), "ok": good,
                             "n_test_frames": len(out), "test_episodes": sorted(out["episode"].unique().tolist()),
                             "train_episodes": split.train_episodes})
    df = pd.DataFrame(rows)
    headline = {}
    for task, key in (("vein_identity", "vein"), ("branch_view", "branch")):
        m = df[(df["split"] == "s1_to_s2") & (df["task"] == task) & df["row"].str.startswith("groot_action_ft")]
        headline[f"action_ft_{key}_s1_to_s2_mean"] = round(float(m["auroc"].mean()), 2)
    t = df[(df["split"] == "s1_to_s2") & (df["task"] == "branch_view") & (df["row"] == "time_only_frac")]
    headline["time_only_branch_s1_to_s2"] = round(float(t["auroc"].iloc[0]), 2)
    headline["paper"] = {"action_ft_vein_s1_to_s2_mean": 0.88, "action_ft_branch_s1_to_s2_mean": 0.18,
                         "time_only_branch_s1_to_s2": 0.87}
    write_json(RESULTS / "faithfulness.json", {"tolerance": TOL, "pass": bool(ok), "headline": headline,
                                               "rows": rows})
    pd.set_option("display.width", 200)
    print(df[["split", "task", "row", "auroc", "reference", "diff", "ok"]].to_string(index=False))
    print(json.dumps(headline, indent=1))
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
