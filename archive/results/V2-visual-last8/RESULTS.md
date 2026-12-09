# V2-visual-last8 — last-8 visual-block adaptation: results

8 of 24 vision blocks trainable.

Selected on **validation**: `checkpoint-20000` (8.839 mm).

Gradient check: **PASS** — blocks [16, 17, 18, 19, 20, 21, 22, 23] received gradient; all others none. The vision blocks did move.


## Every checkpoint, scored on val

| step | trans MAE | × copy_last | × zero_delta | endpoint | sign agr. | dir cos | vs E8 |
|---|---|---|---|---|---|---|---|
| 2000 | 14.229 mm | 0.947 | 0.750 | 25.33 mm | 0.636 | 0.381 | +4.868 mm |
| 4000 | 12.405 mm | 0.826 | 0.654 | 22.05 mm | 0.723 | 0.690 | +3.045 mm |
| 6000 | 11.325 mm | 0.754 | 0.597 | 19.75 mm | 0.740 | 0.698 | +1.964 mm |
| 8000 | 10.526 mm | 0.701 | 0.555 | 18.48 mm | 0.771 | 0.711 | +1.166 mm |
| 10000 | 9.757 mm | 0.650 | 0.515 | 17.34 mm | 0.787 | 0.743 | +0.396 mm |
| 12000 | 9.766 mm | 0.650 | 0.515 | 17.05 mm | 0.792 | 0.772 | +0.406 mm |
| 14000 | 9.220 mm | 0.614 | 0.486 | 16.57 mm | 0.803 | 0.772 | -0.140 mm |
| 16000 | 9.220 mm | 0.614 | 0.486 | 16.49 mm | 0.815 | 0.792 | -0.140 mm |
| 18000 *(2nd)* | 8.852 mm | 0.589 | 0.467 | 15.65 mm | 0.813 | 0.793 | -0.508 mm |
| 20000 **(best)** | 8.839 mm | 0.588 | 0.466 | 15.61 mm | 0.814 | 0.794 | -0.522 mm |

## Ground-truth anchors, same chunks, same generator

| method | trans MAE | uses image? |
|---|---|---|
| `zero_delta` | 18.964 mm | no |
| `copy_last` | 15.021 mm | no |
| `constant_velocity` | 15.317 mm | no |
| `oracle` | 0.000 mm | n/a — this IS the ground truth, 0 by construction |
| **E8 control** (frozen vision) | 9.361 mm | yes |
| **V1 checkpoint-20000** | 8.839 mm | yes |

`oracle` at 0.000 mm is the wiring check: it proves the predictions are being compared against the recorded action and not against themselves.


## Test, read ONCE, on the val-selected checkpoint only

- `checkpoint-20000`: **9.322 mm**, 0.620× copy_last, 0.500× zero_delta (84 episodes / 9383 chunks)
- E8 control on the same split: 9.699 mm, 0.645× copy_last

Selection happened on val. Test was read once, for the selected model, for reporting — not for selection.


## Retention

Kept: `checkpoint-18000`, `checkpoint-20000` — the top two by validation translation MAE.
Deleted: `checkpoint-2000`, `checkpoint-4000`, `checkpoint-6000`, `checkpoint-8000`, `checkpoint-10000`, `checkpoint-12000`, `checkpoint-14000`, `checkpoint-16000`.

Every deleted checkpoint's full val.json is in `val_json/`, and its row is in the table above. The weights are gone; the numbers are not.

