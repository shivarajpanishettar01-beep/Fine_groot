"""The thread caps in run_eval.py must be set BEFORE torch is imported.

Two evaluations deadlocked loading a checkpoint's third safetensors shard --
53 threads, ~1% of one core, ~26k context switches/sec at 92% idle, once for
2h47m. Not disk (no D-state threads), not memory (118 GB free), and both
cleared on a retry with nothing changed. That is thread contention, and the
mitigation is to cap the OpenMP/MKL/tokenizers pools.

The mitigation has a silent failure mode that makes testing it worthwhile:
`OMP_NUM_THREADS` is read when the OpenMP runtime initialises, which happens
on `import torch`. Setting it afterwards changes the variable and nothing else
-- the pools are already built, the code looks correct, and the deadlock comes
back. So the load-bearing assertion here is ORDERING, not presence.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

RUN_EVAL = Path(__file__).resolve().parents[1] / "scripts" / "run_eval.py"
CAPPED = {"OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
          "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"}


def _tree():
    return ast.parse(RUN_EVAL.read_text())


def _first_import_line(tree, module_prefixes) -> int | None:
    """Line of the first import of any module under `module_prefixes`."""
    best = None
    for node in ast.walk(tree):
        mods = []
        if isinstance(node, ast.Import):
            mods = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods = [node.module]
        for m in mods:
            if any(m == p or m.startswith(p + ".") for p in module_prefixes):
                if best is None or node.lineno < best:
                    best = node.lineno
    return best


def _env_setdefault_lines(tree) -> dict[str, int]:
    """Line of each `os.environ.setdefault("VAR", ...)`, including loop forms."""
    out: dict[str, int] = {}
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "setdefault"):
            continue
        if not node.args:
            continue
        arg = node.args[0]
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
            out.setdefault(arg.value, node.lineno)
    # the loop form: for _v in ("OMP_NUM_THREADS", ...): os.environ.setdefault(_v, ...)
    for node in ast.walk(tree):
        if isinstance(node, ast.For) and isinstance(node.iter, (ast.Tuple, ast.List)):
            names = [e.value for e in node.iter.elts
                     if isinstance(e, ast.Constant) and isinstance(e.value, str)]
            if any("THREADS" in n for n in names):
                for n in names:
                    out.setdefault(n, node.lineno)
    return out


def test_every_thread_pool_is_capped():
    found = _env_setdefault_lines(_tree())
    missing = CAPPED - set(found)
    assert not missing, f"uncapped thread pools: {sorted(missing)}"


def test_tokenizers_parallelism_disabled():
    assert "TOKENIZERS_PARALLELISM" in _env_setdefault_lines(_tree())


@pytest.mark.parametrize("var", sorted(CAPPED | {"TOKENIZERS_PARALLELISM"}))
def test_caps_are_set_before_torch_is_imported(var):
    """The load-bearing one: after `import torch` these are decorative."""
    tree = _tree()
    cap_line = _env_setdefault_lines(tree).get(var)
    assert cap_line is not None, f"{var} is never set"
    torch_line = _first_import_line(
        tree, ["torch", "numpy", "_bootstrap", "sonata_groot", "gr00t"])
    assert torch_line is not None, "expected run_eval.py to import a heavy module"
    assert cap_line < torch_line, (
        f"{var} is set on line {cap_line}, after the first heavy import on line "
        f"{torch_line}. OpenMP reads it at runtime init, so this is a silent "
        f"no-op and the loader deadlock returns."
    )


def test_cap_is_overridable():
    """A future box may need a different value; the knob must exist."""
    assert "SONATA_EVAL_THREADS" in RUN_EVAL.read_text()
