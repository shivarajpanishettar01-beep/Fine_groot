#!/usr/bin/env python3
"""Print the E9 checkpoint with the lowest val translation MAE, or nothing."""
import glob, json
best, bv = None, float("inf")
for f in glob.glob("runs/eval/e9_wrist_us_stagenorm-checkpoint-*-val/*/val.json"):
    try:
        d = json.load(open(f))["methods"]
        k = [x for x in d if "e9_stagenorm" in x]
        if not k:
            continue
        v = d[k[0]]["overall"]["trans_mae_mm"]
        ck = f.split("checkpoint-")[1].split("-val")[0]
        if v < bv:
            best, bv = ck, v
    except Exception:
        pass
print(best or "")
