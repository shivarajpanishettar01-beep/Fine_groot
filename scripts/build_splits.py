#!/usr/bin/env python
"""data/labels/frames.parquet -> data/splits/<split>_{train,test}.json (episode lists, sessions). Session-held-out
only; asserts no session or episode is on both sides."""
from __future__ import annotations

import _bootstrap  # noqa: F401

import pandas as pd

from bifdet.data.splits import SPLITS, named_split, rows
from bifdet.utils.io import LABELS, SPLITS as SPLIT_DIR, write_json


def main() -> int:
    lab = pd.read_parquet(LABELS / "frames.parquet")
    for name in SPLITS:
        sp = named_split(lab, name)
        rows(lab, sp)        # leakage check
        write_json(SPLIT_DIR / f"{name}_train.json", {"session": sp.train_session, "episodes": sp.train_episodes})
        write_json(SPLIT_DIR / f"{name}_test.json", {"session": sp.test_session, "episodes": sp.test_episodes})
        print(f"{name}: train {sp.train_session} {sp.train_episodes} | test {sp.test_session} {sp.test_episodes}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
