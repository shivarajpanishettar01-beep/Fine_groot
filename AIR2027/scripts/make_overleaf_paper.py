#!/usr/bin/env python
"""Overleaf package of the AIR 2027 paper: main.tex and only the files it uses.

    python scripts/make_overleaf_paper.py   -> paper/AIR27-VeinVLA.zip

Upload it on Overleaf (New Project -> Upload Project), main file main.tex, compiler pdfLaTeX.
"""
from __future__ import annotations

import re
import zipfile
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1] / "paper"
OUT = PAPER / "AIR27-VeinVLA.zip"


def used_files(tex: str) -> list[str]:
    body = re.sub(r"(?<!\\)%.*", "", tex)
    inputs = [f if f.endswith(".tex") else f + ".tex" for f in re.findall(r"\\input\{([^}]+)\}", body)]
    figures = [f if Path(f).suffix else f + ".pdf" for f in re.findall(r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}", body)]
    bib = [f + ".bib" for f in re.findall(r"\\bibliography\{([^}]+)\}", body)]
    return ["main.tex", *bib, *inputs, *sorted(set(figures))]


def main() -> int:
    files = used_files((PAPER / "main.tex").read_text())
    missing = [f for f in files if not (PAPER / f).is_file()]
    if missing:
        raise SystemExit(f"missing: {missing}")
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(PAPER / f, f)
    print(OUT, *files, sep="\n  ")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
