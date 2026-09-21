# Archived to Google Drive and deleted locally — 2026-09-21

Uploaded to Drive (one-way; the project is NOT inside a synced Drive folder,
verified: no Drive/rclone mount, nothing under $HOME/Google Drive).
Verified before deletion: item counts reconcile with local files+dirs, and
safetensors byte sizes match exactly (4,986,649,584 / 4,970,792,840 /
1,813,017,304).

| folder | Drive folder id | local files | size |
|---|---|---|---|
| `sonata-groot/runs/rig18v2-usonly-finetune` | `1CVToNYYw1OsyiXrNe4B5ScR8iAYTo5_L` | 36 | 22G |
| `sonata-groot/runs/e9-wrist-us-stagenorm` | `1tIjzW0o6z0ZFoNrBhhZ2weK2vJzSCRWd` | 35 | 11G |
| `sonata-groot/runs/cotrain-tum-hkbu-usonly-state` | `1KlNSxfGalKMceQ5yfPmY6sJHYBNfuwXK` | 30 | 11G |
| `sonata-groot/runs/cotrain-tum-hkbu-usonly` | `1BL2ER4O9G76Y5Hn9iqhA7E1igowFQKV6` | 33 | 11G |

## Full file manifest (path, bytes)
```
2176  sonata-groot/runs/rig18v2-usonly-finetune/checkpoint-2000/config.json
646  sonata-groot/runs/rig18v2-usonly-finetune/checkpoint-2000/embodiment_id.json
6975  sonata-groot/runs/rig18v2-usonly-finetune/checkpoint-2000/experiment_cfg/config.yaml
5712  sonata-groot/runs/rig18v2-usonly-finetune/checkpoint-2000/experiment_cfg/conf.yaml
22576  sonata-groot/runs/rig18v2-usonly-finetune/checkpoint-2000/experiment_cfg/dataset_statistics.json
1551  sonata-groot/runs/rig18v2-usonly-finetune/checkpoint-2000/experiment_cfg/final_model_config.json
3608948  sonata-groot/runs/rig18v2-usonly-finetune/checkpoint-2000/experiment_cfg/final_processor_config.json
4986649584  sonata-groot/runs/rig18v2-usonly-finetune/checkpoint-2000/model-00001-of-00003.safetensors
4970792840  sonata-groot/runs/rig18v2-usonly-finetune/checkpoint-2000/model-00002-of-00003.safetensors
1813017304  sonata-groot/runs/rig18v2-usonly-finetune/checkpoint-2000/model-00003-of-00003.safetensors
97931  sonata-groot/runs/rig18v2-usonly-finetune/checkpoint-2000/model.safetensors.index.json
109550  sonata-groot/runs/rig18v2-usonly-finetune/checkpoint-2000/processor_config.json
6249078  sonata-groot/runs/rig18v2-usonly-finetune/checkpoint-2000/statistics.json
28115  sonata-groot/runs/rig18v2-usonly-finetune/checkpoint-2000/trainer_state.json
5841  sonata-groot/runs/rig18v2-usonly-finetune/checkpoint-2000/training_args.bin
64  sonata-groot/runs/rig18v2-usonly-finetune/checkpoint-2000/wandb_config.json
2176  sonata-groot/runs/rig18v2-usonly-finetune/config.json
919538  sonata-groot/runs/rig18v2-usonly-finetune/console.log
8082  sonata-groot/runs/rig18v2-usonly-finetune/env_snapshot.txt
6975  sonata-groot/runs/rig18v2-usonly-finetune/experiment_cfg/config.yaml
5712  sonata-groot/runs/rig18v2-usonly-finetune/experiment_cfg/conf.yaml
22576  sonata-groot/runs/rig18v2-usonly-finetune/experiment_cfg/dataset_statistics.json
1551  sonata-groot/runs/rig18v2-usonly-finetune/experiment_cfg/final_model_config.json
3608948  sonata-groot/runs/rig18v2-usonly-finetune/experiment_cfg/final_processor_config.json
306  sonata-groot/runs/rig18v2-usonly-finetune/launch_command.txt
4986649584  sonata-groot/runs/rig18v2-usonly-finetune/model-00001-of-00003.safetensors
4970792840  sonata-groot/runs/rig18v2-usonly-finetune/model-00002-of-00003.safetensors
1813017304  sonata-groot/runs/rig18v2-usonly-finetune/model-00003-of-00003.safetensors
97931  sonata-groot/runs/rig18v2-usonly-finetune/model.safetensors.index.json
646  sonata-groot/runs/rig18v2-usonly-finetune/processor/embodiment_id.json
109550  sonata-groot/runs/rig18v2-usonly-finetune/processor/processor_config.json
6249078  sonata-groot/runs/rig18v2-usonly-finetune/processor/statistics.json
5620  sonata-groot/runs/rig18v2-usonly-finetune/runconfig.json
1474  sonata-groot/runs/rig18v2-usonly-finetune/train_config.yaml
5841  sonata-groot/runs/rig18v2-usonly-finetune/training_args.bin
64  sonata-groot/runs/rig18v2-usonly-finetune/wandb_config.json
6140  sonata-groot/runs/e9-wrist-us-stagenorm/after_training.log
2179  sonata-groot/runs/e9-wrist-us-stagenorm/checkpoint-20000/config.json
646  sonata-groot/runs/e9-wrist-us-stagenorm/checkpoint-20000/embodiment_id.json
7387  sonata-groot/runs/e9-wrist-us-stagenorm/checkpoint-20000/experiment_cfg/config.yaml
6124  sonata-groot/runs/e9-wrist-us-stagenorm/checkpoint-20000/experiment_cfg/conf.yaml
53848  sonata-groot/runs/e9-wrist-us-stagenorm/checkpoint-20000/experiment_cfg/dataset_statistics.json
1554  sonata-groot/runs/e9-wrist-us-stagenorm/checkpoint-20000/experiment_cfg/final_model_config.json
3565547  sonata-groot/runs/e9-wrist-us-stagenorm/checkpoint-20000/experiment_cfg/final_processor_config.json
4986649584  sonata-groot/runs/e9-wrist-us-stagenorm/checkpoint-20000/model-00001-of-00003.safetensors
4970792840  sonata-groot/runs/e9-wrist-us-stagenorm/checkpoint-20000/model-00002-of-00003.safetensors
1813017304  sonata-groot/runs/e9-wrist-us-stagenorm/checkpoint-20000/model-00003-of-00003.safetensors
97931  sonata-groot/runs/e9-wrist-us-stagenorm/checkpoint-20000/model.safetensors.index.json
107158  sonata-groot/runs/e9-wrist-us-stagenorm/checkpoint-20000/processor_config.json
6224549  sonata-groot/runs/e9-wrist-us-stagenorm/checkpoint-20000/statistics.json
4181783  sonata-groot/runs/e9-wrist-us-stagenorm/checkpoint-20000/trainer_state.json
5841  sonata-groot/runs/e9-wrist-us-stagenorm/checkpoint-20000/training_args.bin
62  sonata-groot/runs/e9-wrist-us-stagenorm/checkpoint-20000/wandb_config.json
2179  sonata-groot/runs/e9-wrist-us-stagenorm/config.json
6881320  sonata-groot/runs/e9-wrist-us-stagenorm/console.log
8149  sonata-groot/runs/e9-wrist-us-stagenorm/env_snapshot.txt
7387  sonata-groot/runs/e9-wrist-us-stagenorm/experiment_cfg/config.yaml
6124  sonata-groot/runs/e9-wrist-us-stagenorm/experiment_cfg/conf.yaml
53848  sonata-groot/runs/e9-wrist-us-stagenorm/experiment_cfg/dataset_statistics.json
1554  sonata-groot/runs/e9-wrist-us-stagenorm/experiment_cfg/final_model_config.json
3565547  sonata-groot/runs/e9-wrist-us-stagenorm/experiment_cfg/final_processor_config.json
311  sonata-groot/runs/e9-wrist-us-stagenorm/launch_command.txt
6881208  sonata-groot/runs/e9-wrist-us-stagenorm/launch.log
646  sonata-groot/runs/e9-wrist-us-stagenorm/processor/embodiment_id.json
107158  sonata-groot/runs/e9-wrist-us-stagenorm/processor/processor_config.json
6224549  sonata-groot/runs/e9-wrist-us-stagenorm/processor/statistics.json
8595  sonata-groot/runs/e9-wrist-us-stagenorm/runconfig.json
0  sonata-groot/runs/e9-wrist-us-stagenorm/scoring.log
1458  sonata-groot/runs/e9-wrist-us-stagenorm/train_config.yaml
5841  sonata-groot/runs/e9-wrist-us-stagenorm/training_args.bin
62  sonata-groot/runs/e9-wrist-us-stagenorm/wandb_config.json
2206  sonata-groot/runs/cotrain-tum-hkbu-usonly-state/checkpoint-6000/config.json
646  sonata-groot/runs/cotrain-tum-hkbu-usonly-state/checkpoint-6000/embodiment_id.json
9756  sonata-groot/runs/cotrain-tum-hkbu-usonly-state/checkpoint-6000/experiment_cfg/config.yaml
8160  sonata-groot/runs/cotrain-tum-hkbu-usonly-state/checkpoint-6000/experiment_cfg/conf.yaml
72872  sonata-groot/runs/cotrain-tum-hkbu-usonly-state/checkpoint-6000/experiment_cfg/dataset_statistics.json
1581  sonata-groot/runs/cotrain-tum-hkbu-usonly-state/checkpoint-6000/experiment_cfg/final_model_config.json
3568325  sonata-groot/runs/cotrain-tum-hkbu-usonly-state/checkpoint-6000/experiment_cfg/final_processor_config.json
4986649584  sonata-groot/runs/cotrain-tum-hkbu-usonly-state/checkpoint-6000/model-00001-of-00003.safetensors
4970792840  sonata-groot/runs/cotrain-tum-hkbu-usonly-state/checkpoint-6000/model-00002-of-00003.safetensors
1813017304  sonata-groot/runs/cotrain-tum-hkbu-usonly-state/checkpoint-6000/model-00003-of-00003.safetensors
97931  sonata-groot/runs/cotrain-tum-hkbu-usonly-state/checkpoint-6000/model.safetensors.index.json
109438  sonata-groot/runs/cotrain-tum-hkbu-usonly-state/checkpoint-6000/processor_config.json
6243573  sonata-groot/runs/cotrain-tum-hkbu-usonly-state/checkpoint-6000/statistics.json
82486  sonata-groot/runs/cotrain-tum-hkbu-usonly-state/checkpoint-6000/trainer_state.json
5841  sonata-groot/runs/cotrain-tum-hkbu-usonly-state/checkpoint-6000/training_args.bin
70  sonata-groot/runs/cotrain-tum-hkbu-usonly-state/checkpoint-6000/wandb_config.json
938919  sonata-groot/runs/cotrain-tum-hkbu-usonly-state/console.log
12170  sonata-groot/runs/cotrain-tum-hkbu-usonly-state/env_snapshot.txt
9756  sonata-groot/runs/cotrain-tum-hkbu-usonly-state/experiment_cfg/config.yaml
8160  sonata-groot/runs/cotrain-tum-hkbu-usonly-state/experiment_cfg/conf.yaml
72872  sonata-groot/runs/cotrain-tum-hkbu-usonly-state/experiment_cfg/dataset_statistics.json
1581  sonata-groot/runs/cotrain-tum-hkbu-usonly-state/experiment_cfg/final_model_config.json
3568325  sonata-groot/runs/cotrain-tum-hkbu-usonly-state/experiment_cfg/final_processor_config.json
646  sonata-groot/runs/cotrain-tum-hkbu-usonly-state/processor/embodiment_id.json
109438  sonata-groot/runs/cotrain-tum-hkbu-usonly-state/processor/processor_config.json
6243573  sonata-groot/runs/cotrain-tum-hkbu-usonly-state/processor/statistics.json
3400  sonata-groot/runs/cotrain-tum-hkbu-usonly-state/runconfig_NEW_EMBODIMENT.json
3339  sonata-groot/runs/cotrain-tum-hkbu-usonly-state/runconfig_TUM_SONATA_FRANKA.json
1702  sonata-groot/runs/cotrain-tum-hkbu-usonly-state/train_config.yaml
70  sonata-groot/runs/cotrain-tum-hkbu-usonly-state/wandb_config.json
2206  sonata-groot/runs/cotrain-tum-hkbu-usonly/checkpoint-40000/config.json
646  sonata-groot/runs/cotrain-tum-hkbu-usonly/checkpoint-40000/embodiment_id.json
9796  sonata-groot/runs/cotrain-tum-hkbu-usonly/checkpoint-40000/experiment_cfg/config.yaml
8200  sonata-groot/runs/cotrain-tum-hkbu-usonly/checkpoint-40000/experiment_cfg/conf.yaml
74839  sonata-groot/runs/cotrain-tum-hkbu-usonly/checkpoint-40000/experiment_cfg/dataset_statistics.json
1581  sonata-groot/runs/cotrain-tum-hkbu-usonly/checkpoint-40000/experiment_cfg/final_model_config.json
3568389  sonata-groot/runs/cotrain-tum-hkbu-usonly/checkpoint-40000/experiment_cfg/final_processor_config.json
4986649584  sonata-groot/runs/cotrain-tum-hkbu-usonly/checkpoint-40000/model-00001-of-00003.safetensors
4970792840  sonata-groot/runs/cotrain-tum-hkbu-usonly/checkpoint-40000/model-00002-of-00003.safetensors
1813017304  sonata-groot/runs/cotrain-tum-hkbu-usonly/checkpoint-40000/model-00003-of-00003.safetensors
97931  sonata-groot/runs/cotrain-tum-hkbu-usonly/checkpoint-40000/model.safetensors.index.json
109494  sonata-groot/runs/cotrain-tum-hkbu-usonly/checkpoint-40000/processor_config.json
6245540  sonata-groot/runs/cotrain-tum-hkbu-usonly/checkpoint-40000/statistics.json
560555  sonata-groot/runs/cotrain-tum-hkbu-usonly/checkpoint-40000/trainer_state.json
5841  sonata-groot/runs/cotrain-tum-hkbu-usonly/checkpoint-40000/training_args.bin
64  sonata-groot/runs/cotrain-tum-hkbu-usonly/checkpoint-40000/wandb_config.json
2206  sonata-groot/runs/cotrain-tum-hkbu-usonly/config.json
4048355  sonata-groot/runs/cotrain-tum-hkbu-usonly/console.log
7990  sonata-groot/runs/cotrain-tum-hkbu-usonly/env_snapshot.txt
9796  sonata-groot/runs/cotrain-tum-hkbu-usonly/experiment_cfg/config.yaml
8200  sonata-groot/runs/cotrain-tum-hkbu-usonly/experiment_cfg/conf.yaml
74839  sonata-groot/runs/cotrain-tum-hkbu-usonly/experiment_cfg/dataset_statistics.json
1581  sonata-groot/runs/cotrain-tum-hkbu-usonly/experiment_cfg/final_model_config.json
3568389  sonata-groot/runs/cotrain-tum-hkbu-usonly/experiment_cfg/final_processor_config.json
97931  sonata-groot/runs/cotrain-tum-hkbu-usonly/model.safetensors.index.json
646  sonata-groot/runs/cotrain-tum-hkbu-usonly/processor/embodiment_id.json
109494  sonata-groot/runs/cotrain-tum-hkbu-usonly/processor/processor_config.json
6245540  sonata-groot/runs/cotrain-tum-hkbu-usonly/processor/statistics.json
3259  sonata-groot/runs/cotrain-tum-hkbu-usonly/runconfig_NEW_EMBODIMENT.json
3218  sonata-groot/runs/cotrain-tum-hkbu-usonly/runconfig_TUM_SONATA_FRANKA.json
1673  sonata-groot/runs/cotrain-tum-hkbu-usonly/train_config.yaml
5841  sonata-groot/runs/cotrain-tum-hkbu-usonly/training_args.bin
64  sonata-groot/runs/cotrain-tum-hkbu-usonly/wandb_config.json
```

## NOT deleted, deliberately

- `sonata-groot/runs/e10-wrist-us-norot` (10 MB) — uploaded, kept locally:
  its `console.log` is the only on-disk record that E10 died at step 594.
- `checkpoint-archive/e9-wrist-us-stagenorm` (11 GB, 18 items) — a SECOND
  copy of E9's weights that was NOT uploaded. The Drive `e9-wrist-us-stagenorm`
  is the `runs/` copy (39 items). Reclaimable, but only after deciding which
  copy to keep.
