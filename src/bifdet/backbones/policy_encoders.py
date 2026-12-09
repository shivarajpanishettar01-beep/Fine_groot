"""ACT and Diffusion Policy encoders (policy-encoder comparison rows of Table 1). GPU env (sonata-groot: torch 2.7).

Models: LeRobot 0.6.0's ACT and DiffusionModel nn.Modules, vendored unchanged in bifdet/third_party/lerobot
(PyPI is unreachable from the lab PC, so LeRobot could not be installed). Losses are LeRobot's:
- ACT: masked L1 on the action chunk + kl_weight (10) x KL of the CVAE latent (ACTPolicy.forward);
- Diffusion: DiffusionModel.compute_loss (epsilon prediction, DDPM, 100 train timesteps).

Training task = the negative control's (behaviour cloning on the RUN3 training split, scripts/prepare_bc_data.py):
input the B-mode frame (grey -> 3 channels, 224 x 224, ImageNet normalisation, as LeRobot's processors do) and the
12-d state (per-step motion + force/torque), output the next H = 16 per-step motions (6-d). State and action are
mean/std normalised with the training-split statistics. Backbones start from ImageNet ResNet18 (LeRobot default).

Pooled feature for the shared head (spec: "the encoder's own pooled feature, else mean-pooled last-layer tokens"):
- ACT: ResNet18 layer4 feature map (512 x 7 x 7) of the policy's backbone, averaged over space -> 512-d. ACT has no
  pooled image vector of its own (its transformer reads the 49 tokens), so this is the mean-pooled last layer.
- Diffusion: the policy's own image embedding, DiffusionRgbEncoder (ResNet18 -> spatial softmax keypoints ->
  linear) -> 64-d, in eval mode (centre crop 208).
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass

import numpy as np

from bifdet.utils.logging import get_logger
from bifdet.utils.seed import seed_everything

log = get_logger("policy_encoders")

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)[:, None, None]
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)[:, None, None]
IMG_KEY = "observation.images.ultrasound"


@dataclass
class PolicyTrainConfig:
    kind: str = "act"             # act | diffusion
    steps: int = 20000
    batch: int = 64
    lr: float = 1e-4
    lr_backbone: float = 1e-5     # ACT only (LeRobot's separate backbone LR)
    weight_decay: float = 1e-4
    horizon: int = 16
    seed: int = 0


def _features(cfg_cls, horizon: int):  # type: ignore[no-untyped-def]
    from bifdet.third_party.lerobot._shim import Feature

    f = dict(image_features={IMG_KEY: Feature((3, 224, 224))}, robot_state_feature=Feature((12,)),
             action_feature=Feature((6,)))
    if cfg_cls.__name__.startswith("ACT"):
        return cfg_cls(**f, chunk_size=horizon, n_action_steps=horizon)
    return cfg_cls(**f, horizon=horizon)


def build(kind: str, horizon: int = 16):  # type: ignore[no-untyped-def]
    from bifdet.third_party.lerobot import _shim as S

    if kind == "act":
        from bifdet.third_party.lerobot.modeling_act import ACT

        cfg = _features(S.ACTConfigLite, horizon)
        return ACT(cfg), cfg
    if kind == "diffusion":
        from bifdet.third_party.lerobot.modeling_diffusion import DiffusionModel

        cfg = _features(S.DiffusionConfigLite, horizon)
        return DiffusionModel(cfg), cfg
    raise ValueError(kind)


def to_image(gray_u8: np.ndarray) -> np.ndarray:
    """(B, 224, 224) uint8 -> (B, 3, 224, 224) float32, ImageNet-normalised."""
    x = gray_u8.astype(np.float32)[:, None] / 255.0
    return ((np.repeat(x, 3, axis=1) - IMAGENET_MEAN) / IMAGENET_STD).astype(np.float32)


class BCData:
    """Chunks over the BC frames. Index t -> state[t] (and t-1 for diffusion), action = motion[t+1 .. t+H]."""

    def __init__(self, z, horizon: int) -> None:  # type: ignore[no-untyped-def]
        self.frames, self.state, self.motion, self.episode = z["frames"], z["state"], z["motion"], z["episode"]
        self.h = horizon
        self.s_mean, self.s_std = self.state.mean(0), self.state.std(0) + 1e-8
        self.a_mean, self.a_std = self.motion.mean(0), self.motion.std(0) + 1e-8
        starts = np.r_[0, np.flatnonzero(np.diff(self.episode)) + 1]
        ends = np.r_[starts[1:], len(self.episode)]
        self.ep_end = np.empty(len(self.episode), np.int64)
        self.ep_start = np.empty(len(self.episode), np.int64)
        for a, b in zip(starts, ends):
            self.ep_end[a:b] = b
            self.ep_start[a:b] = a
        self.valid = np.flatnonzero(np.arange(len(self.episode)) + 1 < self.ep_end)   # at least one future step

    def stats(self) -> dict:
        return {k: getattr(self, k).tolist() for k in ("s_mean", "s_std", "a_mean", "a_std")}

    def batch(self, idx: np.ndarray, n_obs: int) -> dict:
        h = self.h
        fut = idx[:, None] + 1 + np.arange(h)[None]
        pad = fut >= self.ep_end[idx][:, None]
        fut = np.minimum(fut, self.ep_end[idx][:, None] - 1)
        act = (self.motion[fut] - self.a_mean) / self.a_std
        obs_idx = np.stack([np.maximum(idx - (n_obs - 1 - k), self.ep_start[idx]) for k in range(n_obs)], 1)
        st = (self.state[obs_idx] - self.s_mean) / self.s_std                       # (B, n_obs, 12)
        img = to_image(self.frames[obs_idx.reshape(-1)]).reshape(len(idx), n_obs, 3, 224, 224)
        return {"state": st.astype(np.float32), "img": img, "action": act.astype(np.float32), "pad": pad}


def train(z, cfg: PolicyTrainConfig, device: str = "cuda") -> tuple[object, dict]:  # type: ignore[no-untyped-def]
    import torch
    import torch.nn.functional as F

    seed_everything(cfg.seed)
    model, mcfg = build(cfg.kind, cfg.horizon)
    model.to(device).train()
    data = BCData(z, cfg.horizon)
    if cfg.kind == "act":
        bb = [p for n, p in model.named_parameters() if n.startswith("backbone") and p.requires_grad]
        rest = [p for n, p in model.named_parameters() if not n.startswith("backbone") and p.requires_grad]
        opt = torch.optim.AdamW([{"params": rest, "lr": cfg.lr}, {"params": bb, "lr": cfg.lr_backbone}],
                                weight_decay=cfg.weight_decay)
        n_obs = 1
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, betas=(0.95, 0.999), eps=1e-8, weight_decay=1e-6)
        n_obs = mcfg.n_obs_steps
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in opt.param_groups],
                                                total_steps=cfg.steps, pct_start=0.05)
    rng = np.random.default_rng(cfg.seed)
    hist, t0 = [], time.time()
    for step in range(cfg.steps):
        b = data.batch(rng.choice(data.valid, cfg.batch), n_obs)
        st = torch.from_numpy(b["state"]).to(device)
        img = torch.from_numpy(b["img"]).to(device)
        act = torch.from_numpy(b["action"]).to(device)
        pad = torch.from_numpy(b["pad"]).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if cfg.kind == "act":
                batch = {"observation.state": st[:, 0], "observation.images": [img[:, 0]], "action": act,
                         "action_is_pad": pad}
                a_hat, (mu, log_sigma_x2) = model(batch)
                err = F.l1_loss(act, a_hat.float(), reduction="none")
                valid = ~pad.unsqueeze(-1)
                l1 = (err * valid).sum() / (valid.sum() * err.shape[-1]).clamp_min(1)
                kld = (-0.5 * (1 + log_sigma_x2 - mu.pow(2) - log_sigma_x2.exp())).sum(-1).mean()
                loss = l1 + mcfg.kl_weight * kld.float()
            else:
                batch = {"observation.state": st, "observation.images": img[:, :, None], "action": act,
                         "action_is_pad": pad}
                loss = model.compute_loss(batch)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt.step()
        sched.step()
        hist.append(float(loss))
        if (step + 1) % 500 == 0:
            log.info("%s step %d/%d loss %.4f (%.0f s)", cfg.kind, step + 1, cfg.steps, np.mean(hist[-500:]),
                     time.time() - t0)
    info = {"config": asdict(cfg), "model_config": {k: v for k, v in asdict(mcfg).items()
                                                    if not k.endswith("feature") and k != "image_features"},
            "final_loss": float(np.mean(hist[-500:])), "seconds": time.time() - t0, "n_train_frames": int(len(data.valid)),
            "n_train_episodes": int(len(np.unique(data.episode))), "norm_stats": data.stats()}
    return model, info


def encode(model, kind: str, frames_u8: np.ndarray, device: str = "cuda", batch: int = 256) -> np.ndarray:  # type: ignore[no-untyped-def]
    """Pooled image feature of the trained policy's encoder for (N, 224, 224) uint8 grey frames."""
    import torch

    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(frames_u8), batch):
            x = torch.from_numpy(to_image(frames_u8[i:i + batch])).to(device)
            if kind == "act":
                f = model.backbone(x)["feature_map"].float().mean(dim=(2, 3))
            else:
                f = model.rgb_encoder[0](x).float()
            out.append(f.cpu().numpy())
    return np.concatenate(out).astype(np.float32)
