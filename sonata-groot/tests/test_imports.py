"""Nothing in the package may import a GPU library at module import time.

Keeping GPU imports inside functions is what lets the pure-logic suite run on a
laptop with no CUDA, no torch and no dataset. It is easy to break by adding one
top-level import during a debugging session, and the breakage is invisible on
the workstation, so it is checked here.
"""

from __future__ import annotations

import ast
import importlib
from pathlib import Path
import subprocess
import sys

import pytest


PACKAGE = Path(__file__).resolve().parents[1] / "src" / "sonata_groot"

FORBIDDEN_AT_IMPORT = {
    # GPU / model stack
    "torch", "torchvision", "torchcodec", "transformers", "diffusers",
    "deepspeed", "flash_attn", "peft", "accelerate", "safetensors",
    # GR00T-H itself: importing it pulls in torch
    "gr00t", "open_h",
    # Heavy, and only needed when real data is on disk
    "pandas", "pyarrow", "cv2",
}

MODULES = sorted(p.stem for p in PACKAGE.glob("*.py") if p.stem != "__init__")


def _top_level_imports(path: Path) -> set[str]:
    """Module names imported at module scope, ignoring those inside functions."""
    tree = ast.parse(path.read_text())
    names: set[str] = set()
    for node in tree.body:                       # module scope only
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module:
                names.add(node.module.split(".")[0])
    return names


@pytest.mark.parametrize("module", MODULES)
def test_no_forbidden_top_level_imports(module):
    offenders = _top_level_imports(PACKAGE / f"{module}.py") & FORBIDDEN_AT_IMPORT
    assert not offenders, (
        f"sonata_groot/{module}.py imports {sorted(offenders)} at module scope. "
        f"Move it inside the function that needs it -- the pure-logic tests "
        f"have to import this module on a machine with none of that installed."
    )


def test_importing_the_package_pulls_in_nothing_heavy():
    """Belt and braces: actually import everything in a clean interpreter."""
    code = (
        "import sys;"
        f"import {', '.join(f'sonata_groot.{m}' for m in MODULES)};"
        f"bad = sorted(set(sys.modules) & {FORBIDDEN_AT_IMPORT!r});"
        "print(bad)"
    )
    import os

    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(PACKAGE.parent), env.get("PYTHONPATH", "")]
    ).rstrip(os.pathsep)
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True, text=True, check=True,
        cwd=str(PACKAGE.parents[1]), env=env,
    )
    assert out.stdout.strip() == "[]", (
        f"importing sonata_groot loaded {out.stdout.strip()}"
    )


def test_every_module_imports():
    for module in MODULES:
        importlib.import_module(f"sonata_groot.{module}")
