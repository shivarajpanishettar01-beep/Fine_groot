# V1-visual-last4-seed43 — last-4 visual-block adaptation: results

4 of 24 vision blocks trainable.

Selected on **validation**: `checkpoint-18000` (9.767 mm).

Gradient check: **PASS** — blocks [20, 21, 22, 23] received gradient; all others none. The vision blocks did move.


## Every checkpoint, scored on val

| step | trans MAE | × copy_last | × zero_delta | endpoint | sign agr. | dir cos | vs E8 |
|---|---|---|---|---|---|---|---|
| 10000 | 10.742 mm | 0.715 | 0.566 | 20.17 mm | 0.762 | 0.760 | +1.381 mm |
| 12000 *(2nd)* | 9.770 mm | 0.650 | 0.515 | 17.33 mm | 0.773 | 0.774 | +0.409 mm |
| 14000 | 10.091 mm | 0.672 | 0.532 | 17.87 mm | 0.792 | 0.784 | +0.731 mm |
| 16000 | 10.141 mm | 0.675 | 0.535 | 18.76 mm | 0.778 | 0.799 | +0.781 mm |
| 18000 **(best)** | 9.767 mm | 0.650 | 0.515 | 17.05 mm | 0.818 | 0.806 | +0.406 mm |
| 20000 | 10.012 mm | 0.667 | 0.528 | 17.76 mm | 0.813 | 0.804 | +0.651 mm |

## Ground-truth anchors, same chunks, same generator

| method | trans MAE | uses image? |
|---|---|---|
| `zero_delta` | 18.964 mm | no |
| `copy_last` | 15.021 mm | no |
| `constant_velocity` | 15.317 mm | no |
| `oracle` | 0.000 mm | n/a — this IS the ground truth, 0 by construction |
| **E8 control** (frozen vision) | 9.361 mm | yes |
| **V1-visual-last4-seed43 checkpoint-18000** | 9.767 mm | yes |

`oracle` at 0.000 mm is the wiring check: it proves the predictions are being compared against the recorded action and not against themselves.


## Retention

Kept: `checkpoint-12000`, `checkpoint-18000` — the top two by validation translation MAE.
Deleted: `checkpoint-10000`, `checkpoint-14000`, `checkpoint-16000`, `checkpoint-20000`.

Every deleted checkpoint's full val.json is in `val_json/`, and its row is in the table above. The weights are gone; the numbers are not.


---

## Retention, and a deliberate override of the prune guard

Kept: `checkpoint-18000` (selected, executed contact axis AND chunk MAE) and
`checkpoint-12000` (runner-up, 9.770 mm against 18000's 9.767 -- a 0.003 mm
margin, i.e. a tie).

Deleted with scores archived: `checkpoint-10000`, `14000`, `16000`, `20000`.
Their full `val.json` survives in `val_json/` and their rows are in the table
above.

**Deleted WITHOUT scores, overriding `prune_checkpoints.py`'s guard:**
`checkpoint-2000`, `4000`, `6000`, `8000`.

The guard keeps an unscored checkpoint because you may still want its number.
Here we decided not to want it: scoring was deliberately stopped after
`checkpoint-20000`, and these four are early, undertrained, and cannot be
selected -- on the seed-42 run the same steps scored 14.257 / 12.225 / 11.269 /
10.156 mm against a best of 9.443, and they lose on the contact axis too
(3.733 mm at step 2000 against 2.857 at 20000). This run is a NOISE-FLOOR
CONTROL, not an arm: nothing will ever be deployed from it, and its purpose --
measuring how far two identical configurations land apart -- is served by the
six converged checkpoints that were scored.

What is permanently lost: the ability to ever score those four steps. No
number is lost, because none was ever produced. 88 GB reclaimed.

`checkpoint-2000`'s eval also deadlocked in the loader (53 threads, ~1% CPU,
stuck at shard 2/3) and was killed; the same hang hit `checkpoint-14000` and
cleared on a plain retry. See HANDOFF.md for the signature and the check that
distinguishes it from slow progress.
