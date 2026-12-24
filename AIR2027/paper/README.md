# paper/ — "Can a VLA Find Venous Bifurcations in Ultrasound?"

The AIR 2027 paper: a pilot study, six two-column pages including references. ACM primary article template (`acmart`).
`main.tex` is set to the single-column anonymous submission layout; the commented line below it gives the two-column length
check (limit: 6 pages). Compile with pdfLaTeX and BibTeX.

- `main.tex`: the text. It contains **no typed result numbers**: they come from `generated/macros.tex`
  (`\R{method}{task}{split}{key}`, `\RB`, `\ST`, `\DG`, `\WE`, counts). Its one table is built from these macros.
- `figures/`: PDF images. The paper uses `fig_overview` (the teaser, drawn by `scripts/make_teaser_figure.py`), `fig_system`, `fig_task`, `fig_teaser`, `fig_degradation` and `fig_timelines`.
- `generated/` and the graphs are written by `python scripts/make_paper_assets.py` from `results/`.
- **Overleaf:** `python scripts/make_overleaf_paper.py` writes `AIR27-VeinVLA.zip` with only the files `main.tex` uses.
- Not in the paper any more: the capture protocol, the empty v2 table, the ablations and the check against the earlier study.
  They are in the git history of `main.tex` (last version: commit `9221de6`).
- Before submission: the authors check the AI-use declaration. Author names are added only after review.

## companion/ — long-form technical companion (no page limit)

`companion/companion.pdf` (47 pages): every component from first principles, improvement and architectural-novelty ideas (chapter 6), with isometric TikZ diagrams (rig,
detection pipeline, GR00T-H, LoRA), the derivations (attention masking, LoRA parameter count, focal loss, flow matching,
ACT, DDPM, spatial softmax, Otsu, threshold selection, AUROC/AP/ECE, bootstrap, permutation test, quality gates),
every pilot result and the list of remaining work. It uses the same generated macros as the paper.
Figures: `python scripts/make_companion_figures.py`; compile: `cd companion && tectonic companion.tex`.
**Overleaf:** `python scripts/make_overleaf_companion.py` writes `companion_overleaf.zip`, a self-contained copy with
all paths made local (main file `companion.tex`, pdfLaTeX works). Upload it via New Project → Upload Project, and
rerun the script after regenerating figures or numbers.
