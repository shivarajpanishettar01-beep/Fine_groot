# Two envs: PY = CPU analysis (Python 3.14, scikit-learn 1.9: the versions the source paper's RUN4 used),
# GPU = sonata-groot (torch, GR00T-H, PyAV). Set BIFDET_SSD_ROOT if the data SSD is not at "/media/user/Extreme SSD".
PY  ?= /home/user/anaconda3/bin/python
GPU ?= conda run --no-capture-output -n sonata-groot python
# Another dataset: export BIFDET_RUN=v2 and pass DATASET=<export>; the commands are in RERUN_V2.md, section 4.
CONFIG ?= configs/backbone/raw_cnn.yaml
AVAILABLE = chance time_only_frac time_only_elapsed pixels bifurc_like groot_frozen_us groot_frozen_all \
            groot_frozen_wrist groot_frozen_bmode groot_action_ft_s42_us groot_action_ft_s43_us groot_action_ft_s44_us raw_cnn groot_lora

.PHONY: labels splits faithfulness frames bifurc train eval_frame eval_robot ablations stats tables figures fig_tikz all test grep

labels:       ; $(PY) scripts/build_labels.py
splits:       ; $(PY) scripts/build_splits.py
faithfulness: ; $(PY) scripts/check_faithfulness.py
frames:       ; $(GPU) scripts/cache_frames.py $(if $(DATASET),--dataset "$(DATASET)")
bifurc:       ; $(PY) scripts/score_bifurc_like.py
train:        ; $(GPU) scripts/train.py --config $(CONFIG)
eval_frame:   ; $(PY) scripts/evaluate_frame.py --methods $(AVAILABLE)
eval_robot:   ; $(PY) scripts/evaluate_robot.py --methods $(AVAILABLE)
ablations:    ; $(PY) scripts/run_ablations.py
stats:        ; $(PY) scripts/run_stats.py --ours groot_lora
tables:
	$(PY) scripts/make_table1.py --draft && $(PY) scripts/make_table2.py --draft && \
	$(PY) scripts/make_table3.py --draft && $(PY) scripts/make_table4.py --draft
figures: fig_tikz
	$(PY) scripts/make_fig_roc_pr.py && $(PY) scripts/make_fig_degradation.py && $(PY) scripts/make_fig_timelines.py
fig_tikz:
	cd figures && pdflatex -interaction=nonstopmode fig_architecture.tex && pdflatex -interaction=nonstopmode fig_detection_rule.tex
all: labels splits faithfulness frames bifurc train eval_frame eval_robot ablations stats tables figures
test: ; $(PY) -m pytest -q tests
# Forbidden-term check (AGENT_CONTEXT.md): only comments and the action_ft config may mention these.
grep: ; grep -rniE "stop|hazard|commit|pinball|chunk|pause|nats" --include=*.py --include=*.yaml src scripts configs tests || true
