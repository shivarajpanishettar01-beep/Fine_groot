"""Differentiable GR00T-H image encoder (GPU env), used by groot_frozen_bmode and groot_lora.

Weights: the RUN3 B1 checkpoint's pipeline (processor + model) with the BASE GR00T-H N1.7 backbone loaded over it
(sonata-groot export_view_features.load_base_backbone), i.e. the same "frozen" weights as the source paper's base
row. LoRA adapters (peft) go on the VLM: language-model self-attention q/k/v/o and vision-block attention qkv/proj.

Input: the B-mode frame only. The B1 pipeline has two camera slots (wrist, ultrasound); the wrist slot gets a fixed
black frame. Reason: in the language model the ultrasound tokens come after the wrist tokens and attend to them
under causal attention, so with a real wrist image even "ultrasound-token" features would carry wrist (probe
position) information.

Feature: Qwen3 backbone output (`backbone_features`, last kept layer = 16) averaged over the 64 ultrasound image
tokens (the second of the two equal image-token blocks). 2048-d.

Images: grey B-mode -> RGB uint8 at 256 x 256 (the size the Qwen3-VL processor resizes these frames to: a 16 x 16
patch grid, 64 tokens after merging), then the checkpoint's eval image transform and the Qwen3-VL processor.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

LANGUAGE = "scan vein 2 with the ultrasound probe"   # the B1 training sentence, as the processor lower-cases it
IMAGE_SIZE = 256
LORA_TARGETS = r".*(language_model\.layers\.\d+\.self_attn\.(q|k|v|o)_proj|visual\.blocks\.\d+\.attn\.(qkv|proj))"


def _sonata(sonata_groot: Path) -> None:
    for p in (sonata_groot / "src", sonata_groot / "scripts", sonata_groot / "GR00T-H"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))


class GrootTorchEncoder:
    def __init__(self, sonata_groot: Path, checkpoint: Path, profile: str, base_snapshot: Path,
                 device: str = "cuda:0") -> None:
        import torch

        _sonata(sonata_groot)
        from export_view_features import load_base_backbone  # sonata-groot/scripts
        from gr00t.policy.gr00t_policy import Gr00tPolicy
        from sonata_groot import runconfig as R
        from sonata_groot.embodiment import register_config

        cfg = R.load_all_configs(str(sonata_groot / "configs/profiles" / profile))
        tag = register_config(cfg["embodiment"])
        pol = Gr00tPolicy(embodiment_tag=tag, model_path=str(checkpoint), device=device)
        self.base_info = load_base_backbone(pol.model, base_snapshot)
        self.proc, self.model, self.device = pol.processor, pol.model, device
        self.cams = list(pol.modality_configs["video"].modality_keys)
        if self.cams != ["wrist_camera", "ultrasound"]:
            raise ValueError(f"unexpected camera order {self.cams}")
        self.backbone = self.model.backbone            # Qwen3Backbone
        self.image_token_id = self.backbone.model.config.image_token_id
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.model.action_head.to("cpu")              # never used; frees GPU memory
        self._blank = np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), np.uint8)
        self.lora = False
        torch.backends.cuda.matmul.allow_tf32 = True

    def add_lora(self, rank: int = 16, alpha: int = 32, dropout: float = 0.05) -> int:
        from peft import LoraConfig, get_peft_model

        cfg = LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=dropout, target_modules=LORA_TARGETS)
        self.backbone.model = get_peft_model(self.backbone.model, cfg)
        for n, p in self.backbone.model.named_parameters():
            if "lora_" in n:
                p.data = p.data.float()       # adapters in fp32, base weights stay bf16
        self.lora = True
        return sum(p.numel() for p in self.backbone.model.parameters() if p.requires_grad)

    def load_lora(self, adapter_dir: Path) -> None:
        """Trained adapters of scripts/train_groot.py (results/adapters/<name>), for inference only."""
        from peft import PeftModel

        self.backbone.model = PeftModel.from_pretrained(self.backbone.model, str(adapter_dir), is_trainable=False)
        self.lora = True

    def unfreeze_all(self) -> int:
        """Full fine-tune: every vision-block and kept language-layer weight trainable, held in fp32 (bf16 weights
        would round away updates at lr 1e-5); compute stays bf16 under autocast. Embeddings and lm_head stay frozen
        (the pooled image tokens never pass through lm_head)."""
        m = self.backbone.model
        mods = [m.model.visual, m.model.language_model.layers]
        for mod in mods:
            mod.float()
            for p in mod.parameters():
                p.requires_grad_(True)
        # activation memory: full fine-tune needed > 39 GB without this (2026-12-08)
        m.config.use_cache = False
        m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.full = True
        return sum(p.numel() for p in m.parameters() if p.requires_grad)

    def adapter_parameters(self):  # type: ignore[no-untyped-def]
        return [p for p in self.backbone.model.parameters() if p.requires_grad]

    def batch_inputs(self, frames: np.ndarray) -> dict[str, Any]:
        """(B, 256, 256) uint8 grey -> collated VLM inputs on the device."""
        feats = []
        for f in frames:
            rgb = np.repeat(np.asarray(f, np.uint8)[..., None], 3, axis=-1)
            feats.append(self.proc._get_vlm_inputs(
                image_keys=self.cams, images={"wrist_camera": [self._blank], "ultrasound": [rgb]}, masks=None,
                image_transform=self.proc.eval_image_transform, language=LANGUAGE))
        b = self.model.collator(feats)["inputs"]
        return {k: b[k].to(self.device) for k in ("input_ids", "attention_mask", "pixel_values", "image_grid_thw")}

    def pooled(self, frames: np.ndarray, train: bool = False):  # type: ignore[no-untyped-def]
        """(B, 256, 256) grey -> (B, 2048) float32 tensor, mean over the ultrasound image tokens."""
        import torch

        self.backbone.train(train)
        b = self.batch_inputs(frames)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = self.backbone.model(**b, output_hidden_states=True)
        h = out.hidden_states[-1].float()
        m = b["input_ids"] == self.image_token_id
        n = m.sum(1)
        if not torch.all(n == n[0]) or int(n[0]) % 2:
            raise RuntimeError(f"unexpected image-token counts {n.tolist()}")
        half = int(n[0]) // 2
        tok = h[m].view(h.shape[0], int(n[0]), h.shape[-1])
        return tok[:, half:].mean(1)                   # ultrasound block

    def encode_all(self, frames: np.ndarray, batch: int = 32) -> np.ndarray:
        import torch

        out = []
        with torch.no_grad():
            for i in range(0, len(frames), batch):
                out.append(self.pooled(frames[i:i + batch], train=False).cpu().numpy())
        return np.concatenate(out).astype(np.float32)
