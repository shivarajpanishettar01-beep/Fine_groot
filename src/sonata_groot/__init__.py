"""Vision-only offline evaluation of GR00T-H on the TUM SonATA ultrasound dataset.

No module in this package may import torch, transformers or any other GPU
library at import time. GPU imports live inside functions so that the
pure-logic test suite runs on a laptop. `tests/test_imports.py` enforces this.
"""

__version__ = "0.1.0"
