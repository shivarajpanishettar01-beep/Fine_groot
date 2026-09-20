# Build the report.
#   make            -> main.pdf and supplementary.pdf
#   make figures    -> regenerate figures and tables from runs/eval/
#   make clean
#
# The engine is tectonic, installed IN THE CONDA ENV (not system-wide) and
# found by absolute path rather than through PATH. `command -v` in a $(shell)
# runs in a bare shell without the env activated, so it reported "no LaTeX
# found" on a box where tectonic was sitting in the env all along. Absolute
# paths are how PY is resolved two lines up, for the same reason.
PY := /home/user/anaconda3/envs/sonata-groot/bin/python
ENVBIN := /home/user/anaconda3/envs/sonata-groot/bin
LATEX := $(firstword $(wildcard $(ENVBIN)/tectonic) $(shell command -v tectonic latexmk pdflatex 2>/dev/null | head -1))

all: main.pdf supplementary.pdf

# Everything a build actually depends on. The rule used to list only %.tex and
# preamble.tex, so editing an \input chapter or regenerating a table left the
# PDF untouched and `make` reported success -- the V2 chapter was written,
# `make` said nothing to do, and the 61-page PDF on disk was the previous one.
DEPS := $(wildcard *.tex) $(wildcard tables/*.tex) $(wildcard figures/*.pdf)

all: main.pdf supplementary.pdf

%.pdf: %.tex preamble.tex $(DEPS)
ifeq ($(LATEX),)
	@echo "No LaTeX found. Install one of:"
	@echo "  sudo apt install texlive-latex-recommended texlive-fonts-recommended texlive-latex-extra"
	@echo "  conda install -c conda-forge tectonic"
	@echo "...or upload this folder to overleaf.com."
	@exit 1
else
	$(LATEX) -X compile --keep-logs $< || \
	  { latexmk -pdf -interaction=nonstopmode $< || pdflatex -interaction=nonstopmode $<; \
	    pdflatex -interaction=nonstopmode $< >/dev/null; }
endif

figures:
	cd .. && $(PY) scripts/make_paper_figures.py && $(PY) scripts/make_paper_tables.py

clean:
	rm -f *.aux *.log *.out *.toc *.fls *.fdb_latexmk *.synctex.gz

.PHONY: all figures clean
