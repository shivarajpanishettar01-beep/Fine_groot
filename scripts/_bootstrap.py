"""Put `src/` on the path so the scripts run from a checkout without install.

`pip install -e .` also works and is what README step 1 does; this exists so
that a script run straight out of a fresh clone does not fail with an import
error before it can tell you anything useful.
"""

from __future__ import annotations

from pathlib import Path
import sys

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
