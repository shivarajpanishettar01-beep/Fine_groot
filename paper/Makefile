# Build the report. Requires a LaTeX distribution (not installed on this box).
#   make            -> main.pdf and supplementary.pdf
#   make figures    -> regenerate figures and tables from runs/eval/
#   make clean
PY := /home/user/anaconda3/envs/sonata-groot/bin/python
LATEX := $(shell command -v latexmk pdflatex tectonic 2>/dev/null | head -1)

all: main.pdf supplementary.pdf

%.pdf: %.tex preamble.tex
ifeq ($(LATEX),)
	@echo "No LaTeX found. Install one of:"
	@echo "  sudo apt install texlive-latex-recommended texlive-fonts-recommended texlive-latex-extra"
	@echo "  conda install -c conda-forge tectonic"
	@echo "...or upload this folder to overleaf.com."
	@exit 1
else
	latexmk -pdf -interaction=nonstopmode $< || pdflatex -interaction=nonstopmode $<
	pdflatex -interaction=nonstopmode $< >/dev/null   # resolve refs/ToC
endif

figures:
	cd .. && $(PY) scripts/make_paper_figures.py && $(PY) scripts/make_paper_tables.py

clean:
	rm -f *.aux *.log *.out *.toc *.fls *.fdb_latexmk *.synctex.gz

.PHONY: all figures clean
