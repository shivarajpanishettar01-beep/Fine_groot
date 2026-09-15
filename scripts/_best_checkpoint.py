#!/usr/bin/env python
"""Print the tag of the best-on-val checkpoint for a profile. Used by rig_finetune.sh."""
import glob, json, re, sys

prof = sys.argv[1]
best = (None, float("inf"))
for f in sorted(glob.glob(f"runs/eval/{prof}-*-val/*/val.json")):
    j = json.load(open(f))
    for n, m in j["methods"].items():
        if n.startswith("ft_"):
            v = m["overall"]["trans_mae_mm"]
            if v < best[1]:
                mt = re.search(rf"{re.escape(prof)}-(.+)-val", f)
                best = (mt.group(1) if mt else None, v)
print(best[0] or "")
