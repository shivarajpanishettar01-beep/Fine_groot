#!/usr/bin/env python
"""Per-session quality gates for a newly labelled session (CAPTURE_PROTOCOL.md section 7). Run it the same day.

    python scripts/check_session.py --labels data/labels/frames.parquet --session session_20261125

Reads a frame-label table (scripts/build_labels.py output). Every description must parse into a phase (that is
checked when the table is built). Prints each gate as PASS / FAIL with its number and writes
results/session_checks/<session>.json. Exit code 1 if any hard gate fails.

Hard gates (the benchmark is not interpretable without them):
- G1 time confound: inside the session, the time-only control (elapsed s) scored leave-one-episode-out on branch
  view has AUROC <= 0.65. This is the gate the source paper's data fails (0.87 across sessions).
- G2 onset spread: the human view onsets span >= 15 s between their 10th and 90th percentile, and >= 25% of
  them come in the first third of their episode.
- G3 episode mix: >= 6 episodes with a view onset, >= 4 with none (wrong vein), >= 2 view-first episodes (onset
  <= 3 s after contact).
- G4 duration spread: episode durations are not fixed (coefficient of variation >= 0.2).
Soft gates (reported):
- lifted share (probe_lifted frames / all) <= 25%;
- positives per target episode >= 30 frames (1 s at 30 fps);
- one-branch negatives present (the hardest negatives).
"""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from bifdet.baselines.time_only import time_features
from bifdet.data.labels import task_frames, view_windows
from bifdet.eval.protocol import loeo_scores
from bifdet.heads import logistic
from bifdet.utils.io import LABELS, RESULTS, write_json


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", default=str(LABELS / "frames.parquet"))
    ap.add_argument("--session", required=True)
    a = ap.parse_args()
    lab = pd.read_parquet(a.labels)
    s = lab[lab["session"] == a.session]
    if s.empty:
        raise SystemExit(f"no frames for session {a.session}; have {sorted(lab['session'].unique())}")
    wins = view_windows(s)
    eps = sorted(s["episode"].unique())
    dur = s.groupby("episode")["t"].max()
    contact = s[s["phase"] != "probe_lifted"].groupby("episode")["t"].min()
    onsets, onset_frac, view_first = [], [], 0
    for e in eps:
        if wins.get(int(e)):
            on = wins[int(e)][0][0]
            onsets.append(on)
            onset_frac.append(on / max(dur[e], 1e-6))
            view_first += int(on - contact.get(e, 0.0) <= 3.0)
    n_target = sum(bool(wins.get(int(e))) for e in eps)
    n_none = len(eps) - n_target

    r: dict = {"session": a.session, "n_episodes": len(eps), "n_target": n_target, "n_no_view": n_none}
    gates: list[tuple[str, bool, bool, str]] = []        # name, pass, hard, detail

    t = task_frames(s, "branch_view")
    if t["label"].nunique() == 2 and t["episode"].nunique() >= 2:
        p, ok = loeo_scores(logistic.make_head, time_features(t, "elapsed"), t["label"].to_numpy(),
                            t["episode"].to_numpy())
        auc = float(roc_auc_score(t["label"].to_numpy()[ok], p[ok])) if ok.sum() and len(set(t["label"][ok])) == 2 else float("nan")
    else:
        auc = float("nan")
    r["time_only_loeo_auroc"] = auc
    gates.append(("G1 time confound (time-only LOEO AUROC <= 0.65)", bool(auc <= 0.65), True, f"{auc:.2f}"))

    if onsets:
        spread = float(np.percentile(onsets, 90) - np.percentile(onsets, 10))
        early = float(np.mean(np.asarray(onset_frac) <= 1 / 3))
    else:
        spread, early = float("nan"), float("nan")
    r.update(onset_spread_s=spread, early_onset_share=early, onsets_s=onsets)
    gates.append(("G2 onset spread (P90-P10 >= 15 s, >= 25% in first third)", bool(spread >= 15 and early >= 0.25),
                  True, f"spread {spread:.1f} s, early {early:.0%}"))
    gates.append(("G3 episode mix (>= 6 view, >= 4 no view, >= 2 view-first)",
                  n_target >= 6 and n_none >= 4 and view_first >= 2, True,
                  f"{n_target} view, {n_none} no view, {view_first} view-first"))
    cv = float(dur.std() / dur.mean()) if len(dur) > 1 else float("nan")
    r["duration_cv"] = cv
    gates.append(("G4 duration spread (CV >= 0.2)", bool(cv >= 0.2), True,
                  f"CV {cv:.2f}, {dur.min():.0f}-{dur.max():.0f} s"))

    lifted = float((s["phase"] == "probe_lifted").mean())
    pos_per = s[s["both_branches_visible"]].groupby("episode").size()
    one_branch = int(s["description"].str.lower().str.contains("follow one branch of", regex=False).sum())
    r.update(lifted_share=lifted, min_positive_frames=int(pos_per.min()) if len(pos_per) else 0,
             one_branch_frames=one_branch)
    gates.append(("lifted share <= 25%", lifted <= 0.25, False, f"{lifted:.0%}"))
    gates.append(("positives per view episode >= 30 frames", bool(len(pos_per) and pos_per.min() >= 30), False,
                  f"min {int(pos_per.min()) if len(pos_per) else 0}"))
    gates.append(("one-branch negatives present", one_branch > 0, False, f"{one_branch} frames"))

    r["gates"] = [{"gate": g, "pass": p, "hard": h, "value": d} for g, p, h, d in gates]
    write_json(RESULTS / "session_checks" / f"{a.session}.json", r)
    for g, p, h, d in gates:
        print(f"{'PASS' if p else 'FAIL'}{'' if h else ' (soft)'}  {g}: {d}")
    return 0 if all(p for _, p, h, _ in gates if h) else 1


if __name__ == "__main__":
    sys.exit(main())
