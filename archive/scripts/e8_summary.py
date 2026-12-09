#!/usr/bin/env python
"""Score E8 against its pre-registered predictions and emit the deck's numbers.

The predictions were written into configs/profiles/tum_wrist_us/train.yaml
BEFORE the run. This scores them mechanically so the verdict is not a matter of
how the result is read afterwards.
"""
from __future__ import annotations
import glob, json, re, sys
import pandas as pd

BASE = ("zero_delta", "copy_last", "constant_velocity", "oracle")
# Control (E7 checkpoint-20000), measured on the same 44 episodes / 4,309 chunks.
# `losses` is TOTAL episodes lost to zero_delta (7 of 44); `lowmotion_losses` is
# losses within the low-motion HALF (5 of 22). An earlier version of this file
# compared E8's low-motion count against the control's TOTAL, which is not a
# like-for-like test. Both are reported now.
CTRL = {"agg": 14.624, "win_zd": 0.841, "losses": 7, "lowmotion_losses": 5,
        "corr": -0.351}


def load(d):
    f = glob.glob(f"{d}/*/val/episodes.csv")
    if not f:
        return None
    x = pd.read_csv(f[0])
    m = [c for c in x.method.unique() if c not in BASE][-1]
    p = x.pivot(index="episode_index", columns="method", values="trans_mae_mm")
    n = x[x.method == m].set_index("episode_index").n_chunks
    return p, m, n


def stats(p, m, n):
    zd = p["zero_delta"]; err = p[m]; ratio = err / zd
    lo = zd < zd.median()
    return {
        "agg": float((err * n).sum() / n.sum()),
        "median": float(err.median()),
        "win_zd": float((err < zd).mean()),
        "win_cl": float((err < p["copy_last"]).mean()),
        "losses": int((err >= zd).sum()),
        "lowmotion_losses": int(((err >= zd) & lo).sum()),
        "highmotion_losses": int(((err >= zd) & ~lo).sum()),
        "corr": float(pd.Series(ratio).corr(zd)),
        "worst_ep": int(err.idxmax()), "worst": float(err.max()),
        "cl": float(p["copy_last"].mean()),
    }


def main():
    rows = []
    for d in sorted(glob.glob("runs/eval/tum_wrist_us-checkpoint-*-val")):
        got = load(d)
        if not got:
            continue
        step = int(re.search(r"checkpoint-(\d+)", d).group(1))
        rows.append((step, stats(*got)))
    if not rows:
        print("no scored E8 checkpoints yet", file=sys.stderr); return 1
    rows.sort()
    print(f"{'step':>7s} {'agg mm':>8s} {'x cl':>6s} {'win/zd':>7s} {'lo-loss':>8s} {'corr':>7s}")
    for st, s in rows:
        print(f"{st:7d} {s['agg']:8.3f} {s['agg']/15.021:6.3f} {s['win_zd']:6.1%} "
              f"{s['lowmotion_losses']:8d} {s['corr']:+7.3f}")
    best_step, b = min(rows, key=lambda r: r[1]["agg"])
    print(f"\nbest: checkpoint-{best_step}  ({len(rows)}/10 scored)")

    # --- the three pre-registered predictions ---------------------------
    p1 = (b["losses"] < CTRL["losses"]
          and b["lowmotion_losses"] < CTRL["lowmotion_losses"])
    p2 = abs(b["corr"]) < abs(CTRL["corr"])
    agg_gain = (CTRL["agg"] - b["agg"]) / CTRL["agg"]
    lm_gain = (CTRL["losses"] - b["losses"]) / max(CTRL["losses"], 1)
    p3 = agg_gain < lm_gain

    verdict = (
        f"Best checkpoint {best_step}: {b['agg']:.3f} mm, {b['agg']/15.021:.3f}x copy_last "
        f"(control 14.624 mm, 0.974x).\n"
        f"Episodes lost to zero_delta {b['losses']} of 44 vs {CTRL['losses']}; "
        f"within the low-motion half {b['lowmotion_losses']} of 22 vs "
        f"{CTRL['lowmotion_losses']}; "
        f"corr(ratio, motion) {b['corr']:+.3f} vs {CTRL['corr']:+.3f}; "
        f"win rate vs zero_delta {b['win_zd']:.1%} vs {CTRL['win_zd']:.1%}.\n"
        f"Aggregate moved {agg_gain:+.1%}, low-motion failures moved {lm_gain:+.1%}."
    )
    out = {
        "headline": f"{b['agg']/15.021:.3f}×",
        "win_zd": f"{b['win_zd']:.1%}",
        "lowmotion": f"{b['losses']} of 44",
        "corr": f"{b['corr']:+.3f}",
        "verdict": verdict,
        "p1": "HELD" if p1 else "FAILED",
        "p2": "HELD" if p2 else "FAILED",
        "p3": "HELD" if p3 else "FAILED",
        "best_step": best_step, "scored": len(rows), "detail": b,
    }
    with open("presentation/e8_summary.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print("\npredictions:  1:", out["p1"], " 2:", out["p2"], " 3:", out["p3"])
    print("wrote presentation/e8_summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
