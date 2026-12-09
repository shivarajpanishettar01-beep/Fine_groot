# archive/dual_head/ — the dual-head (view head + stop head) idea, parked 2026-12-08

The project pivoted on 2026-12-08 to **detection only**, keeping just the view head. The new code base is
`../../../bifurcation-detection/`, a sibling of `sonata-groot/`. These files belong to the stop-head side, or
to the dual-head orchestration, and are kept here unchanged.

| File | What it did |
|---|---|
| `scripts/export_k_draws.py` | K seeded action chunks per held-out chunk, for the safe-chunk selector and the π_k analyses |
| `scripts/measure_batched_latency.py` | Latency of K batched draws, for the selector |
| `scripts/export_pilot_embeddings.py` | φ at pilot hold times, for the stop head / hazard model |
| `scripts/run4_view_features.sh`, `post_bif.sh`, `post_run4.sh`, `finish_bif.sh`, `run4_finish.sh`, `move_run4_s42.sh` | RUN3/RUN4 orchestration. They call `run_policy_hazard.py` and `run_view_head_vla.py` in the rss27 repo |

They import `_bootstrap`, so to run one again, copy it back into `scripts/`.

## The rest of the dual-head work (not moved; it lives on the data SSD)

- `/media/user/Extreme SSD/code/rss27-intent-main/`: the dual-head paper repo (stop head, hazard, commit rule,
  ask scheduler).
- `/media/user/Extreme SSD/code/run4/rss27-intent-main/`: the RUN4 copy. It holds the view-head code
  (`usintent/leakage/view_head.py`, `visibility.py`), the cached GR00T features
  (`results/view_head_vla/features/`) and the reference numbers that `bifurcation-detection` reproduces
  (`reports/WORKSTATION_RUN4_results/`).

While the data SSD is mounted as `Extreme SSD1`, replace `Extreme SSD` with `Extreme SSD1` in these paths.

`scripts/export_view_features.py` stays in `scripts/`: the detection repo uses it to extract GR00T features.
