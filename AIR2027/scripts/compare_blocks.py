#!/usr/bin/env python
"""Same block or other block, with equal training size: is a drop between blocks caused by the change of session?

    BIFDET_RUN=v2 python scripts/compare_blocks.py --list                 # the splits to train and score
    BIFDET_RUN=v2 python scripts/compare_blocks.py [--seed 0]             # after scoring them

Every session is scored twice on the same frames: by a detector trained on the other sessions of its own block
(`s2_dev_<session>`) and by one trained on as many sessions of the other block (`s2_cross_<session>`). A within-block
result from one large set and a cross-block result from another would mix session and training size; this does not.
LoRA uses one number of steps for both: the one chosen in the OTHER block (configs/backbone/groot_lora_v2.yaml), because
the scored session never took part in that choice.
Needs at least two sessions per block. Writes results/compare_blocks__seed<k>.json.
"""
from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse

import numpy as np

from bifdet import methods as M
from bifdet.data.splits import blocks
from bifdet.eval.stats import sign_flip_test
from bifdet.utils.io import CALIBRATION, CONFIGS, IS_PILOT, RESULTS, load_yaml, read_json, score_name, write_json

METHODS = ["time_only_frac", "pixels", "raw_cnn", "bifurc_like", "groot_frozen_bmode", "groot_lora"]


def lora_steps(test_block: str) -> int:
    direction = "s1_to_s2" if test_block == "S2" else "s2_to_s1"
    n = load_yaml(CONFIGS / "backbone" / "groot_lora_v2.yaml")["train"]["steps"][direction]
    if not n:
        raise SystemExit(f"the number of steps for {direction} is not chosen yet (configs/backbone/groot_lora_v2.yaml)")
    return int(n)


def splits_of(method: str, block: str, session: str) -> tuple[str, str]:
    """(same-block split, other-block split) of one session."""
    end = f"__steps{lora_steps(block)}" if method == "groot_lora" else ""
    return tuple(f"{block.lower()}_{kind}_{session}{end}" for kind in ("dev", "cross"))


def main() -> int:
    if IS_PILOT:
        raise SystemExit("the pilot has one session per block, so nothing can be held out: set BIFDET_RUN")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--methods", nargs="+", default=METHODS)
    ap.add_argument("--seed", type=int, default=0, help="seed of the trained methods")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    held = [(b, s) for b, ss in blocks().items() for s in ss]
    if a.list:
        for m in a.methods:
            print(m, *(sp for b, s in held for sp in splits_of(m, b, s)))
        return 0
    out = {}
    for m in a.methods:
        rows = []
        for b, s in held:
            stems = [score_name(m, "branch_view", sp, M.score_seed(m, a.seed)) for sp in splits_of(m, b, s)]
            same, other = (read_json(RESULTS / "metrics" / f"{x}.json") for x in stems)
            size = [read_json(CALIBRATION / f"{x}.json") for x in stems]
            if (same["n"], same["n_pos"], same["test_episodes"]) != (other["n"], other["n_pos"], other["test_episodes"]):
                raise ValueError(f"{m}, {s}: the two detectors were scored on different frames")
            rows.append({"block": b, "session": s, "same_block": same["auroc"], "other_block": other["auroc"],
                         "train_episodes": [c["n_train_episodes"] for c in size],
                         "train_frames": [c["n_train_frames"] for c in size]})
        d = np.array([r["same_block"] - r["other_block"] for r in rows])
        ok = ~np.isnan(d)                       # a session with one class has no AUROC
        if not ok.any():
            raise ValueError(f"{m}: no session with both classes")
        out[m] = {"sessions": rows, "same_block": float(np.mean([r["same_block"] for r, k in zip(rows, ok) if k])),
                  "other_block": float(np.mean([r["other_block"] for r, k in zip(rows, ok) if k])),
                  "difference": sign_flip_test(d[ok])}
        t = out[m]["difference"]
        print(f"{m:20s} same block {out[m]['same_block']:.2f}  other block {out[m]['other_block']:.2f}  "
              f"difference {t['mean']:+.2f} (p={t['p']:.3f}, {t['n']} sessions, smallest possible p {t['min_p']:.3f})")
    print(write_json(RESULTS / f"compare_blocks__seed{a.seed}.json", out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
