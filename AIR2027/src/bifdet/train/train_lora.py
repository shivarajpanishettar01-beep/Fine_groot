"""LoRA GR00T-H training with the detection objective (OURS). GPU env.

Data (all from the TRAINING session only):
- branch / vein loss on the task frames (labels from data/labels), plus, for branch view, mined hard negatives
  (data/hard_negatives.py: out-of-task frames of the training session in the four hard categories, ranked by the
  REAL scores of the frozen-B-mode baseline's head fit on the same training frames);
- phase auxiliary loss on every training-session frame (data/labels.phases_in: 6 phases, 7 if the data has one-branch frames).

Loss = focal(branch) + phase_weight * CE(phase). Sampling: class-balanced over the branch label, hard negatives
weighted by `hard_negative_factor`. Augmentation: data/augment.py (ultrasound-realistic) on every training image.
Model: LoRA adapters (rank 16) + LayerNorm/Linear branch head + Linear phase head on the pooled ultrasound tokens.

After training, the adapters are kept and the encoder's pooled features for EVERY frame are exported; the shared
logistic head is then fit on them (eval/protocol.py), like every other backbone. The training heads are dropped.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from bifdet.data.augment import AugmentConfig, augment
from bifdet.data.labels import phases_in, task_frames
from bifdet.data.splits import Split
from bifdet.train.losses import detection_loss
from bifdet.utils.logging import get_logger
from bifdet.utils.seed import seed_everything

log = get_logger("train_lora")


@dataclass
class LoraTrainConfig:
    rank: int = 16
    alpha: int = 32
    dropout: float = 0.05
    steps: int = 600
    batch: int = 16
    lr_adapter: float = 1e-4
    lr_head: float = 1e-3
    weight_decay: float = 0.01
    phase_weight: float = 0.5
    hard_negative_factor: float = 3.0
    phase_batch: int = 8          # extra frames per step for the phase loss only
    augment: bool = True
    seed: int = 0
    full: bool = False            # True = full fine-tune (groot_full): no adapters, all VLM weights trainable


def build_training_set(labels: pd.DataFrame, task: str, split: Split, hard_neg: pd.DataFrame | None
                       ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Returns (rows, branch labels, sampling weights, phase rows) for the training session."""
    rows = task_frames(labels, task)
    tr = rows[split.is_train(rows["session"])]
    r = tr.index.to_numpy()
    y = tr["label"].to_numpy().astype(np.float32)
    hn = np.zeros(len(r), bool)
    if hard_neg is not None and len(hard_neg):
        extra = np.setdiff1d(hard_neg.index.to_numpy(), r)
        r = np.r_[r, extra]
        y = np.r_[y, np.zeros(len(extra), np.float32)]
        hn = np.r_[hn, np.ones(len(extra), bool)]
    # class-balanced: half the draws positive, half negative (hard negatives count as negatives; train_lora then
    # up-weights them by hard_negative_factor)
    pos = y == 1
    w = np.where(pos, 0.5 / max(pos.sum(), 1), 0.5 / max((~pos).sum(), 1))
    w = w / w.sum()
    phase_rows = labels.index[split.is_train(labels["session"])].to_numpy()
    return r, y, w, phase_rows


def train_lora(enc, frames: np.ndarray, row_to_frame: np.ndarray, labels: pd.DataFrame, task: str, split: Split,
               hard_neg: pd.DataFrame | None, cfg: LoraTrainConfig) -> dict:  # type: ignore[no-untyped-def]
    """`enc`: a GrootTorchEncoder. `frames[row_to_frame[i]]` is the image of labels row i. Trains in place."""
    import torch
    from torch import nn

    seed_everything(cfg.seed)
    n_trainable = enc.unfreeze_all() if cfg.full else enc.add_lora(cfg.rank, cfg.alpha, cfg.dropout)
    r, y, w, phase_rows = build_training_set(labels, task, split, hard_neg)
    if hard_neg is not None and len(hard_neg):
        hn_mask = np.isin(r, hard_neg.index.to_numpy()) & (y == 0)
        w = np.where(hn_mask, w * cfg.hard_negative_factor, w)
        w = w / w.sum()
    phases = phases_in(labels)
    phase_id = labels["phase"].map({p: i for i, p in enumerate(phases)}).to_numpy()
    dim = 2048
    branch_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 1)).to(enc.device)
    phase_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, len(phases))).to(enc.device)
    opt = torch.optim.AdamW([{"params": enc.adapter_parameters(), "lr": cfg.lr_adapter},
                             {"params": list(branch_head.parameters()) + list(phase_head.parameters()),
                              "lr": cfg.lr_head}], weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[cfg.lr_adapter, cfg.lr_head], total_steps=cfg.steps,
                                                pct_start=0.1)
    rng = np.random.default_rng(cfg.seed)
    acfg = AugmentConfig()

    def imgs(rows_: np.ndarray) -> np.ndarray:
        out = []
        for i in rows_:
            f = frames[row_to_frame[i]]
            if cfg.augment:
                f = (augment(f.astype(np.float32) / 255.0, acfg, rng) * 255).round().astype(np.uint8)
            out.append(f)
        return np.stack(out)

    hist = []
    for step in range(cfg.steps):
        b = rng.choice(len(r), cfg.batch, p=w)
        extra = rng.choice(phase_rows, cfg.phase_batch)
        rows_b = np.r_[r[b], extra]
        feats = enc.pooled(imgs(rows_b), train=True)
        logit = branch_head(feats[: cfg.batch]).squeeze(-1)
        plog = phase_head(feats)
        yb = torch.from_numpy(y[b]).to(enc.device)
        pb = torch.from_numpy(phase_id[rows_b].astype(np.int64)).to(enc.device)
        loss = detection_loss(logit, yb, plog, pb, cfg.phase_weight)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(enc.adapter_parameters(), 1.0)
        opt.step()
        sched.step()
        hist.append(float(loss))
        if (step + 1) % 50 == 0:
            log.info("%s %s step %d/%d loss %.4f", task, split.name, step + 1, cfg.steps, float(np.mean(hist[-50:])))
    return {"config": asdict(cfg), "n_trainable_params": int(n_trainable), "n_train_rows": int(len(r)),
            "n_hard_negatives": int(0 if hard_neg is None else len(hard_neg)), "final_loss": float(np.mean(hist[-50:])),
            "train_session": split.train_session, "n_phase_rows": int(len(phase_rows)), "phases": phases}
