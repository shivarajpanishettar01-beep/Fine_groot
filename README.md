# Fine_groot

Fine-tuning NVIDIA GR00T-H for robotic ultrasound (UR7e + Telemed probe + vascular phantom), and the AIR 2027 paper
built on it.

| Folder | What it is | Start here |
|---|---|---|
| [`AIR2027/`](AIR2027/README.md) | **The AIR 2027 submission.** Session-held-out benchmark for bifurcation-view detection: labels, splits, every encoder (GR00T-H frozen / LoRA / full / action-FT, ACT, Diffusion Policy, CNN, pixels, BIFURC-like, time-only control), evaluation and statistics, the paper (`AIR2027/paper/main.tex`, ACM sigconf) and the technical companion (`AIR2027/paper/companion/companion.pdf`). | `AIR2027/README.md`, `AIR2027/AGENT_CONTEXT.md` |
| [`sonata-groot/`](sonata-groot/README.md) | The GR00T-H fine-tuning code base the benchmark depends on: teleop-bag → LeRobot converter, GR00T-H training/eval wrapper, profiles, capture protocol v2 and printable session sheets. Older studies are in `sonata-groot/archive/`. | `sonata-groot/README.md` |

**Keep the two folders side by side.** `AIR2027` loads GR00T-H through `../sonata-groot` (see
`AIR2027/configs/paths.yaml`).

## Running

- Environments: the analysis code (`AIR2027`, CPU) runs in a Python 3.14 env with scikit-learn 1.9; everything that
  touches GR00T-H runs in the `sonata-groot` conda env (Python 3.10, torch 2.7.1 cu128, GR00T-H at commit `d8369db`,
  cloned into `sonata-groot/GR00T-H/` per `sonata-groot/README.md`).
- Data and checkpoints are not in git. The data drive is expected at `/media/user/Extreme SSD` (override with
  `BIFDET_SSD_ROOT`); RUN3 checkpoints are read from `<drive>/sonata-groot-runs/`.
- Large caches (`AIR2027/results/{frames,features,adapters,policies,bc}`) are not in git; regenerate them with the
  scripts listed in `AIR2027/README.md` (frame cache ~1 min, frozen GR00T features ~4 min, LoRA ~11 min per run).
- Checks after cloning: `cd AIR2027 && python -m pytest tests && python scripts/check_faithfulness.py` (must print
  PASS), and `cd sonata-groot && ./run_tests.sh`.
