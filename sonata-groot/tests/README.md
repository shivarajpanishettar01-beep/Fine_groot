# tests/

```bash
./run_tests.sh                       # everything that runs on CPU (~25 s): 569 pass, 3 skip
./run_tests.sh tests/test_action_alignment.py
US_LEROBOT_ROOT="/media/user/Extreme SSD/lerobot" ./run_tests.sh -m needs_data   # checks against the real datasets
```

`run_tests.sh` turns off auto-loaded pytest plugins, because ROS 2's `launch_testing` breaks collection on
this machine. Markers: `needs_data` (datasets on disk) and `needs_gpu` (GPU plus GR00T-H weights). Neither
runs by default.

## Tests to know about

| File | What it protects |
|---|---|
| `test_action_alignment.py` | Writes a synthetic us_teleop episode, reads it with **GR00T-H's own loader and processor**, and requires chunk step k to be the pose at t+k, exactly equal to the eval target. It also pins the old one-step bug, the guard that refuses a wrong profile, and (`needs_data`) that the real datasets are `next_pose`. |
| `test_decode_roundtrip.py` | GR00T-H's encode and decode of an action chunk is lossless. Rotation is not normalized. |
| `test_us_teleop.py` | The bag → LeRobot converter: grid, clock, split ranges, twist held as a step, mark parsing and placement, and the label sheet (valid rows plus six kinds of bad row that must be refused). |
| `test_baselines.py`, `test_metrics.py` | Baselines and error measures. |
| `test_imports.py` | No module imports torch at import time. |
| `test_safety.py`, `test_runtime.py`, `test_receding_horizon.py`, `test_confidence.py`, `test_contact_detect.py` | The closed-loop guards. |

## Support files

- **`conftest.py`:** shared fixtures.
- **`test_writer.py`:** also provides the `write_dataset` and `open_dataset` fixtures that other tests import.
- **`_hkbu_fixture.py`:** `_write_case`, a minimal HKBU-shaped dataset, used by `test_derived_state.py`.
  Copied verbatim from `archive/tests/test_hkbu.py`.

## Tests that skip in this tree

These three tests read files that moved to `archive/`. They run again if the files are restored.

- `test_derived_state.py::test_state_configs_embed_the_right_keys`, both cases (HKBU and TUM configs).
- `test_rig.py::test_camera_spec_parsing` (`convert_rig_bags.py`).

## Archived tests

`archive/tests/` holds the tests of archived code: experiments, data_quality, foldstats, cotrain/prune and hkbu.
