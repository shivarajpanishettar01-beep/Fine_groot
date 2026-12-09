# paper/ — "VLA-Based Bifurcation-View Detection in Ultrasound: A Controlled Session-Held-Out Benchmark"

ACM primary article template (`acmart`, `sigconf`). Upload `overleaf_upload.zip` to Overleaf (New Project → Upload
Project), or compile locally: `tectonic main.tex`.

- `main.tex`: the text. It contains **no typed result numbers**: every number comes from `generated/macros.tex`
  (`\R{method}{task}{split}{key}`, `\RB`, `\ST`, `\DG`, counts) and the tables from `generated/tab_*.tex`.
- `figures/`: the 5 data figures. The architecture and detection-rule figures are TikZ, inside `main.tex`.
- `generated/` and `figures/` are written by `python scripts/make_paper_assets.py` from `results/`. When the
  main-study results exist, rerun the pipeline and that script, then recompile. Red `[TBD: …]` marks what the main
  study still has to fill in (Table 6, and two sentences in the abstract and discussion).
- `references.bib`: earlier project entries plus entries verified on 2026-12-08. Check page numbers before
  submission.
- Authors, affiliations and the conference block are placeholders.

## companion/ — long-form technical companion (no page limit)

`companion/companion.pdf` (47 pages): every component from first principles, improvement and architectural-novelty ideas (chapter 6), with isometric TikZ diagrams (rig,
detection pipeline, GR00T-H, LoRA), the derivations (attention masking, LoRA parameter count, focal loss, flow matching,
ACT, DDPM, spatial softmax, Otsu, threshold selection, AUROC/AP/ECE, bootstrap, permutation test, quality gates),
every pilot result and the list of remaining work. It uses the same generated macros as the paper.
Figures: `python scripts/make_companion_figures.py`; compile: `cd companion && tectonic companion.tex`.
**Overleaf:** `python scripts/make_overleaf_companion.py` writes `companion_overleaf.zip`, a self-contained copy with
all paths made local (main file `companion.tex`, pdfLaTeX works). Upload it via New Project → Upload Project, and
rerun the script after regenerating figures or numbers.
