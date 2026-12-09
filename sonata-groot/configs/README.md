# configs/

A **profile** is one folder under `configs/profiles/<name>/` with four YAML files. Every script takes
`--config-dir configs/profiles/<name>`.

| File | What it sets |
|---|---|
| `dataset.yaml` | Which dataset (`root`, `subset`), camera `streams`, chunk `horizon`, which `splits` to read, eval stride. |
| `embodiment.yaml` | What the model sees and predicts: `tag`, base model, state keys, `streams` (order matters), `action_horizon`, **`action_alignment`**, `language_key`. |
| `train.yaml` | Recipe: which parts are trained, image size and crop, augmentation, batch, learning rate, steps, seed, `output_dir`. |
| `eval.yaml` | Eval splits, stride, `copy_last` as the comparison bar. |

The four files directly in `configs/` are the **defaults**. They are used when a script gets no `--config-dir`,
and the tests read them. They still describe the original TUM SonATA setup, so always pass a profile for
bifurcation work.

### `action_alignment` (added 2026-12-07)

- `next_pose`: for every us_teleop dataset (`action[t] = state[t+1]`). The model reads action rows t..t+15,
  i.e. the poses at t+1..t+16, which is exactly what the eval scores.
- `current_pose`: only for the TUM SonATA layout, and the default when the field is missing. Profiles written
  before the fix have no field, so they keep their original (one-step-ahead) meaning.
  `scripts/run_train.py` refuses to train one on us_teleop data.

TUM, HKBU, rig and cotrain configs, and all non-bifurcation profiles, are in `archive/configs/`.
