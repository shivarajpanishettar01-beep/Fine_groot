#!/usr/bin/env python
"""Agreement of two annotators: Cohen's kappa per frame on view_state and on branch_visible (docs/LABEL_RULE.md, section 6).

    python scripts/label_agreement.py <first.csv> <second.csv>     # two files of scripts/convert_us_ann.py

Uses the episodes in both files. For branch_visible, "not scored" (-1) counts as a third answer. The target is 0.8.
Writes results/<run>/label_agreement.json.
"""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse

import pandas as pd
from sklearn.metrics import cohen_kappa_score

from bifdet.data.us_ann import expand
from bifdet.utils.io import RESULTS, write_json


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("first")
    ap.add_argument("second")
    a = ap.parse_args()
    first, second = pd.read_csv(a.first), pd.read_csv(a.second)
    for name, s in ((a.first, first), (a.second, second)):
        if "label_source" in s.columns and (s["label_source"] == "automated").any():
            raise SystemExit(f"{name} holds automatic states that nobody checked; two drafts agree by themselves")
    x, y = expand(first), expand(second)
    both = sorted(set(x["episode"]) & set(y["episode"]))
    if not both:
        raise SystemExit("the two files share no episode")
    x, y = x[x["episode"].isin(both)], y[y["episode"].isin(both)]
    m = x.merge(y, on=["episode", "frame"], suffixes=("_1", "_2"), validate="one_to_one")
    if not len(m) == len(x) == len(y):
        raise SystemExit("the two files do not cover the same frames")
    out = {"episodes": both, "n_frames": len(m)}
    for c in ("view_state", "branch_visible"):
        out[c] = {"kappa": float(cohen_kappa_score(m[f"{c}_1"], m[f"{c}_2"])),
                  "agreement": float((m[f"{c}_1"] == m[f"{c}_2"]).mean())}
        print(f"{c:15s} kappa {out[c]['kappa']:.2f}, same answer on {out[c]['agreement']:.0%} of {len(m)} frames")
    print(pd.crosstab(m["view_state_1"], m["view_state_2"]))
    print(write_json(RESULTS / "label_agreement.json", out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
