# V3-visual-last12 — last-12 visual-block adaptation: results

12 of 24 vision blocks trainable.

Selected on **validation**: `checkpoint-18000` (8.918 mm).

Gradient check: **PASS** — blocks [12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23] received gradient; all others none. The vision blocks did move.


## Every checkpoint, scored on val

| step | trans MAE | × copy_last | × zero_delta | endpoint | sign agr. | dir cos | vs E8 |
|---|---|---|---|---|---|---|---|
| 2000 | 13.499 mm | 0.899 | 0.712 | 23.98 mm | 0.691 | 0.559 | +4.138 mm |
| 4000 | 13.467 mm | 0.897 | 0.710 | 24.70 mm | 0.664 | 0.611 | +4.106 mm |
| 6000 | 11.304 mm | 0.753 | 0.596 | 20.19 mm | 0.740 | 0.719 | +1.943 mm |
| 8000 | 10.203 mm | 0.679 | 0.538 | 18.03 mm | 0.737 | 0.724 | +0.842 mm |
| 10000 | 9.794 mm | 0.652 | 0.516 | 17.33 mm | 0.782 | 0.761 | +0.433 mm |
| 12000 | 9.720 mm | 0.647 | 0.513 | 16.93 mm | 0.798 | 0.782 | +0.359 mm |
| 14000 | 9.033 mm | 0.601 | 0.476 | 15.98 mm | 0.811 | 0.791 | -0.327 mm |
| 16000 | 9.041 mm | 0.602 | 0.477 | 15.84 mm | 0.815 | 0.800 | -0.319 mm |
| 18000 **(best)** | 8.918 mm | 0.594 | 0.470 | 15.80 mm | 0.818 | 0.798 | -0.443 mm |
| 20000 *(2nd)* | 8.835 mm | 0.588 | 0.466 | 15.56 mm | 0.819 | 0.802 | -0.525 mm |

## Ground-truth anchors, same chunks, same generator

| method | trans MAE | uses image? |
|---|---|---|
| `zero_delta` | 18.964 mm | no |
| `copy_last` | 15.021 mm | no |
| `constant_velocity` | 15.317 mm | no |
| `oracle` | 0.000 mm | n/a — this IS the ground truth, 0 by construction |
| **E8 control** (frozen vision) | 9.361 mm | yes |
| **V3-visual-last12 checkpoint-18000** | 8.918 mm | yes |

`oracle` at 0.000 mm is the wiring check: it proves the predictions are being compared against the recorded action and not against themselves.


## Test, read ONCE, on the val-selected checkpoint only

- `checkpoint-18000`: **9.335 mm**, 0.620× copy_last, 0.501× zero_delta (84 episodes / 9383 chunks)
- E8 control on the same split: 9.699 mm, 0.645× copy_last

Selection happened on val. Test was read once, for the selected model, for reporting — not for selection.


## Retention

Kept: `checkpoint-18000`, `checkpoint-20000` — the top two by validation translation MAE.
Deleted: `checkpoint-2000`, `checkpoint-4000`, `checkpoint-6000`, `checkpoint-8000`, `checkpoint-10000`, `checkpoint-12000`, `checkpoint-14000`, `checkpoint-16000`.

Every deleted checkpoint's full val.json is in `val_json/`, and its row is in the table above. The weights are gone; the numbers are not.

