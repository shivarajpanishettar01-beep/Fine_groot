# V1 — last-4 visual-block adaptation: results

Selected on **validation**: `checkpoint-18000` (9.443 mm).

Gradient check: **PASS** — blocks [20, 21, 22, 23] received gradient; all others none. The vision blocks did move.


## Every checkpoint, scored on val

| step | trans MAE | × copy_last | × zero_delta | endpoint | sign agr. | dir cos | vs E8 |
|---|---|---|---|---|---|---|---|
| 2000 | 14.257 mm | 0.949 | 0.752 | 25.51 mm | 0.651 | 0.452 | +4.896 mm |
| 4000 | 12.225 mm | 0.814 | 0.645 | 22.51 mm | 0.721 | 0.688 | +2.864 mm |
| 6000 | 11.269 mm | 0.750 | 0.594 | 19.79 mm | 0.725 | 0.705 | +1.908 mm |
| 8000 | 10.156 mm | 0.676 | 0.536 | 17.79 mm | 0.781 | 0.741 | +0.795 mm |
| 10000 | 9.846 mm | 0.655 | 0.519 | 17.50 mm | 0.792 | 0.767 | +0.485 mm |
| 12000 | 9.804 mm | 0.653 | 0.517 | 17.07 mm | 0.794 | 0.783 | +0.443 mm |
| 14000 | 9.684 mm | 0.645 | 0.511 | 17.10 mm | 0.807 | 0.788 | +0.323 mm |
| 16000 | 9.777 mm | 0.651 | 0.516 | 17.64 mm | 0.811 | 0.791 | +0.416 mm |
| 18000 **(best)** | 9.443 mm | 0.629 | 0.498 | 16.76 mm | 0.811 | 0.795 | +0.082 mm |
| 20000 *(2nd)* | 9.474 mm | 0.631 | 0.500 | 16.72 mm | 0.811 | 0.798 | +0.113 mm |

## Ground-truth anchors, same chunks, same generator

| method | trans MAE | uses image? |
|---|---|---|
| `zero_delta` | 18.964 mm | no |
| `copy_last` | 15.021 mm | no |
| `constant_velocity` | 15.317 mm | no |
| `oracle` | 0.000 mm | n/a — this IS the ground truth, 0 by construction |
| **E8 control** (frozen vision) | 9.361 mm | yes |
| **V1 checkpoint-18000** | 9.443 mm | yes |

`oracle` at 0.000 mm is the wiring check: it proves the predictions are being compared against the recorded action and not against themselves.


## Test, read ONCE, on the val-selected checkpoint only

- `checkpoint-18000`: **9.253 mm**, 0.615× copy_last, 0.497× zero_delta (84 episodes / 9383 chunks)
- E8 control on the same split: 9.699 mm, 0.645× copy_last

Selection happened on val. Test was read once, for the selected model, for reporting — not for selection.


## Retention

Kept: `checkpoint-18000`, `checkpoint-20000` — the top two by validation translation MAE.
Deleted: `checkpoint-2000`, `checkpoint-4000`, `checkpoint-6000`, `checkpoint-8000`, `checkpoint-10000`, `checkpoint-12000`, `checkpoint-14000`, `checkpoint-16000`.

Every deleted checkpoint's full val.json is in `val_json/`, and its row is in the table above. The weights are gone; the numbers are not.

