# Project report (LaTeX)

Two documents, both compilable standalone:

- `main.tex` — the report: results, analysis, future plans
- `supplementary.tex` — configurations, full tables, defects, reproduction

## Compiling

**Tectonic is installed in the `sonata-groot` conda env** (added 2026-09-12,
recorded in `environment.yml`). Both PDFs build here:

```
conda activate sonata-groot
cd paper && tectonic -X compile main.tex && tectonic -X compile supplementary.tex
```

`main.pdf` is 36 pages, 12 figures, 16 generated tables. Regenerate the numbers
first with `make figures` if any eval has changed.

**Two rules for the table fragments in `tables/`**, both learned by breaking the
build on 2026-09-12:

1. A fragment must **not** end with `\\`. It is `\input` inside a `tabular`,
   and TeX's `\\` scans past the end-of-file boundary for an optional argument,
   swallowing the following `\bottomrule` ("Misplaced \noalign"). The template
   supplies the terminator: `\inputtable{x} \\` before `\bottomrule`.
2. A fragment must **not** start with `\multicolumn`. `\input` has already
   begun the cell, so TeX raises "Misplaced \omit".

`make_paper_tables.py` asserts both.

Older options, if you would rather not use the env's tectonic:

1. **Overleaf** — upload this whole `paper/` folder, set `main.tex` as the root
   document. Nothing else to configure.
2. **Locally**, once TeX is available:
   ```
   sudo apt install texlive-latex-recommended texlive-fonts-recommended texlive-latex-extra
   make
   ```
3. **Tectonic** (single binary, no root, but it does modify the conda env):
   ```
   conda install -c conda-forge tectonic && tectonic main.tex
   ```

## Regenerating the numbers

Every figure and table is generated from `runs/eval/**/val.json`. Nothing is
transcribed by hand — `docs/PROJECT_REVIEW.md` §2.6 had already drifted from the data
it described, which is why this is scripted.

```
make figures
```

which runs `scripts/make_paper_figures.py` and `scripts/make_paper_tables.py`.

## Architecture figure

`figures/architecture.tex` is native TikZ (vector, editable) and is what
`main.tex` uses. **It was written but never compiled** — there is no LaTeX on the
machine that produced it — so if it misbehaves, `main.tex` carries a commented
one-line switch to `figures/architecture_fallback.pdf`, which was rendered and
visually checked. Both show the same thing.

## Citations

`references.bib` holds 20 real entries. Six are marked `NEEDS-CONFIRMATION`
where the work is certain but its exact bibliographic form is not, and arXiv
IDs throughout are reproduced from memory — **spot-check them before
submitting**. Every entry is cited or `\nocite`d, so none will silently vanish.

## Layout

```
paper/
  main.tex              report
  supplementary.tex     supplementary material
  preamble.tex          shared packages/styles
  Makefile
  references.bib        20 entries; 6 flagged NEEDS-CONFIRMATION
  figures/
    architecture.tex    TikZ architecture diagram (primary, uncompiled)
    architecture_fallback.pdf  rendered + visually verified alternative
    *.pdf / *.png       8 result figures, vector + preview
  tables/               13 generated .tex row fragments
  results_index.json    flat index of all 42 eval files
```

Figures are emitted as both PDF and PNG; LaTeX picks the PDF.
