#!/usr/bin/env python
"""Every Table 3 row that can run now (frozen / action-FT / camera / head / strict label / vein task), both split
directions. Rows that need training (LoRA, full) are skipped with their reason by evaluate_frame.py."""
from __future__ import annotations

import _bootstrap  # noqa: F401
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = [
    (["pixels", "groot_frozen_us", "groot_frozen_all", "groot_frozen_wrist", "groot_frozen_us_mlp", "groot_lora",
      "groot_full"] + [f"groot_action_ft_s{s}_{c}" for s in (42, 43, 44) for c in ("us", "all")],
     ["branch_view", "vein_identity"]),
    (["groot_frozen_us", "time_only_frac"], ["branch_view_strict"]),
]


def main() -> int:
    for methods, tasks in RUNS:
        subprocess.run([sys.executable, str(HERE / "evaluate_frame.py"), "--methods", *methods, "--tasks", *tasks],
                       check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
