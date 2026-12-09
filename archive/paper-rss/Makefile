# Build the RSS/CoRL submission draft.
#   make            -> main.pdf
#   make clean
#
# tectonic lives in the conda env, found by absolute path: `command -v` inside
# $(shell) runs without the env on PATH and reports "no LaTeX found" on a box
# that has one. Same reason PY is absolute.
ENVBIN := /home/user/anaconda3/envs/sonata-groot/bin
LATEX  := $(firstword $(wildcard $(ENVBIN)/tectonic) $(shell command -v tectonic 2>/dev/null))
DEPS   := $(wildcard *.tex) $(wildcard figures/*.pdf)

all: main.pdf

main.pdf: main.tex preamble.tex $(DEPS)
	$(LATEX) -X compile --keep-logs main.tex

clean:
	rm -f *.aux *.log *.out *.toc *.fls *.fdb_latexmk

.PHONY: all clean
