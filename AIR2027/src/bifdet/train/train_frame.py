"""Single-frame end-to-end training for encoders that have no pretrained weights (the raw-pixel CNN).

Trains encoder + a linear classifier on the TRAINING session's task frames only (focal loss, class-balanced
sampling, ultrasound augmentation), then exports the encoder's pooled features for every cached frame. The
shared head is then fit on those features by eval/protocol.py, exactly as for every other backbone.
Runs in the GPU env (torch).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from bifdet.data.augment import AugmentConfig, augment
from bifdet.data.labels import task_frames
from bifdet.data.splits import Split
from bifdet.train.losses import focal_loss
from bifdet.utils.logging import get_logger
from bifdet.utils.seed import seed_everything

log = get_logger("train_frame")


@dataclass
class TrainConfig:
    epochs: int = 15
    batch: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-4
    augment: bool = True
    seed: int = 0
    device: str = "cuda"


def train_raw_cnn(frames: np.ndarray, frame_rows: np.ndarray, labels: pd.DataFrame, task: str, split: Split,
                  cfg: TrainConfig) -> tuple[np.ndarray, dict]:
    """frames: (N, H, W) uint8, row i = labels row frame_rows[i]. Returns (features for every frame, info)."""
    import torch
    from torch import nn

    from bifdet.backbones.raw_cnn import build_cnn, preprocess

    seed_everything(cfg.seed)
    rows = task_frames(labels, task)
    tr = rows[split.is_train(rows["session"])]
    pos_of_row = pd.Series(np.arange(len(frame_rows)), index=frame_rows)
    idx = pos_of_row.reindex(tr.index).to_numpy()
    if np.isnan(idx).any():
        raise ValueError("training frames missing from the frame cache")
    idx = idx.astype(int)
    y = tr["label"].to_numpy().astype(np.float32)
    x_all = preprocess(frames)[:, 0]                       # (N, 128, 128) in [0, 1]
    net = build_cnn()
    clf = nn.Linear(128, 1)
    model = nn.Sequential(net, clf).to(cfg.device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    w = np.where(y == 1, 0.5 / max(y.mean(), 1e-6), 0.5 / max(1 - y.mean(), 1e-6))   # class-balanced sampling
    rng = np.random.default_rng(cfg.seed)
    acfg = AugmentConfig()
    steps = max(1, len(idx) // cfg.batch)
    for ep in range(cfg.epochs):
        model.train()
        tot = 0.0
        for _ in range(steps):
            b = rng.choice(len(idx), cfg.batch, p=w / w.sum())
            xb = np.stack([augment(x_all[idx[i]], acfg, rng) if cfg.augment else x_all[idx[i]] for i in b])
            xb = torch.from_numpy(xb[:, None]).to(cfg.device)
            yb = torch.from_numpy(y[b]).to(cfg.device)
            loss = focal_loss(model(xb).squeeze(-1), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss)
        log.info("%s %s epoch %d/%d loss %.4f", task, split.name, ep + 1, cfg.epochs, tot / steps)
    net.eval()
    feats = []
    with torch.no_grad():
        for i in range(0, len(x_all), 256):
            feats.append(net(torch.from_numpy(x_all[i:i + 256, None]).to(cfg.device)).cpu().numpy())
    info = {"train_session": split.train_session, "n_train_frames": int(len(idx)),
            "n_train_episodes": int(tr["episode"].nunique()), **cfg.__dict__}
    return np.concatenate(feats).astype(np.float32), info
