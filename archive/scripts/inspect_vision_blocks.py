#!/usr/bin/env python3
"""Map the vision tower of the checkpoint this project actually loads.

    python scripts/inspect_vision_blocks.py                      # map only
    python scripts/inspect_vision_blocks.py --unfreeze-last 4    # map + freeze report
    python scripts/inspect_vision_blocks.py --unfreeze-last 4 \
        --out runs/V1-visual-last4/diagnostics                   # write the JSON

Why a script and not a comment in a config: `model.visual.blocks` is an
assumption until the loaded model says so. This prints what is there -- module
path, class, block count, the parameter names of each block -- and, with
--unfreeze-last, applies `sonata_groot.visual_freeze.partial_freeze_vision` and
reports exactly which parameters would train.

Loads the vision tower ONLY (`Qwen3VLForConditionalGeneration` at
`model.model_name`), on CPU, unless --full-model is given. That is the same
weights GR00T-H puts in the backbone and it costs seconds instead of the ~6 GB
and minutes of the whole GR00T-H checkpoint. Use --full-model when the question
is about the action head or the projector as well.
"""

from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import json
from pathlib import Path
import sys

from sonata_groot import runconfig as R
from sonata_groot import visual_freeze as VF


def load_vision_only(model_name: str):
    """The Qwen3-VL wrapper whose `.visual` GR00T-H uses as its vision tower."""
    import torch
    from transformers import Qwen3VLForConditionalGeneration

    return Qwen3VLForConditionalGeneration.from_pretrained(
        model_name, dtype=torch.float32
    )


def load_full_model(base_model: str):
    """The real GR00T-H checkpoint, through GR00T-H's own AutoModel path."""
    from transformers import AutoModel

    return AutoModel.from_pretrained(
        base_model,
        tune_llm=False,
        tune_visual=True,
        tune_projector=True,
        tune_diffusion_model=True,
        trust_remote_code=True,
    )


def _gradient_check(model, tower, n_unfreeze: int) -> dict:
    """Forward a real-shaped image batch through the tower, backward, report.

    This is the cheap standing check: it uses the REAL weights and the REAL
    module, but synthetic pixels and a sum-of-outputs objective, so it runs on
    CPU in seconds and needs no dataset. It answers exactly one question --
    does a gradient reach blocks 20-23 and not blocks 0-19 -- which is the
    question `requires_grad` and optimizer membership cannot answer.

    The full-fidelity version of this check is what training itself writes to
    `diagnostics/gradient_check.json`, over real batches and the real
    flow-matching loss. Run this one when you want the answer without a GPU
    hour; trust that one for the run you actually launched.

    NOTE it does NOT exercise gradient checkpointing. The Trainer turns that on
    later, and `visual_freeze.exempt_trainable_blocks_from_checkpointing`
    turns it back off for the trainable blocks -- the interaction that silently
    killed these gradients the first time. Only a real run tests that path.
    """
    import torch

    from sonata_groot import visual_freeze as VF

    # Qwen3-VL wants a flat (tokens, channels*temporal*patch*patch) tensor plus
    # a (t, h, w) grid. 224x392 at patch 16 is a 14 x 24 grid after the
    # temporal patch, which is the shape V1 actually trains on.
    grid_t, grid_h, grid_w = 1, 14, 24
    n_tokens = grid_t * grid_h * grid_w
    cfg = tower.config
    dim = cfg.in_channels * cfg.temporal_patch_size * cfg.patch_size**2
    pixel_values = torch.randn(n_tokens, dim, dtype=next(tower.parameters()).dtype)
    grid_thw = torch.tensor([[grid_t, grid_h, grid_w]], dtype=torch.long)

    tower.train()
    tower.zero_grad(set_to_none=True)
    out = tower(pixel_values, grid_thw)
    (out[0] if isinstance(out, tuple) else out).float().square().mean().backward()

    report = VF.gradient_report(model, unfreeze_last_n=n_unfreeze)
    print("\n=== gradient check (real weights, synthetic pixels) ===")
    for entry in report["per_block"]:
        norm = entry["grad_norm"]
        flag = "TRAINABLE" if entry["requires_grad"] else "frozen"
        shown = "none" if norm is None else f"{norm:.6f}"
        if entry["requires_grad"] or entry["block"] >= len(report["per_block"]) - n_unfreeze - 2:
            print(f"  block {entry['block']:2d}  {flag:10s}  grad_norm {shown}")
    checks = report["checks"]
    print(f"  frozen blocks have no gradient : {checks['frozen_blocks_have_no_grad']}")
    print(f"  trainable blocks have gradient : {checks['trainable_blocks_have_grad']}")
    print(f"  trainable set is {checks['expected_trainable_blocks']}"
          f" (observed {checks['observed_trainable_blocks']})")
    print(f"  RESULT: {'PASS' if checks['pass'] else 'FAIL'}")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config-dir", default=None,
                        help="profile directory; default configs/")
    parser.add_argument("--full-model", action="store_true",
                        help="load the whole GR00T-H checkpoint rather than "
                             "the vision backbone alone (slow, ~6 GB)")
    parser.add_argument("--unfreeze-last", type=int, default=None,
                        help="apply the partial freeze and report what trains")
    parser.add_argument("--expect-blocks", type=int, default=VF.EXPECTED_VISION_BLOCKS,
                        help="0 to skip the depth assertion")
    parser.add_argument("--list-params", action="store_true",
                        help="print every parameter name of the first and last "
                             "block")
    parser.add_argument("--gradient-check", action="store_true",
                        help="run a real forward+backward through the tower "
                             "and print per-block gradient norms. Requires "
                             "--unfreeze-last.")
    parser.add_argument("--out", default=None,
                        help="directory to write the JSON reports into")
    args = parser.parse_args()

    configs = R.load_all_configs(args.config_dir)
    embodiment_cfg = configs["embodiment"]
    train_cfg = configs["train"]

    if args.full_model:
        print(f"loading {embodiment_cfg.base_model} (full GR00T-H) ...")
        model = load_full_model(embodiment_cfg.base_model)
    else:
        model_name = train_cfg.get("model_name", "nvidia/Cosmos-Reason2-2B")
        print(f"loading {model_name} (vision backbone only) ...")
        model = load_vision_only(model_name)

    print("\n=== modules whose name mentions vision ===")
    for name, module in model.named_modules():
        if "vis" in name.rsplit(".", 1)[-1].lower():
            n = sum(p.numel() for p in module.parameters())
            print(f"  {name or '<root>'}  {type(module).__name__}  {n / 1e6:.1f} M params")

    path, tower, blocks = VF.find_vision_tower(model)
    total = sum(p.numel() for p in tower.parameters())
    print("\n=== vision tower ===")
    print(f"  path         {path}")
    print(f"  class        {type(tower).__name__}")
    print(f"  block list   {type(blocks).__name__}[{len(blocks)}] of "
          f"{type(blocks[0]).__name__}")
    print(f"  parameters   {total / 1e6:.1f} M")
    per_block = sum(p.numel() for p in blocks[0].parameters())
    print(f"  per block    {per_block / 1e6:.1f} M  "
          f"({len(blocks) * per_block / 1e6:.1f} M in blocks, "
          f"{(total - len(blocks) * per_block) / 1e6:.1f} M elsewhere: "
          f"{', '.join(n for n, _ in tower.named_children() if n != 'blocks')})")

    if args.list_params:
        for idx in (0, len(blocks) - 1):
            print(f"\n=== parameters of block {idx} ===")
            for n, p in blocks[idx].named_parameters():
                print(f"  {path}.blocks.{idx}.{n}  {tuple(p.shape)}  {p.numel()}")

    payload: dict = {
        "model": (embodiment_cfg.base_model if args.full_model
                  else train_cfg.get("model_name", "nvidia/Cosmos-Reason2-2B")),
        "loaded": "full_groot_h" if args.full_model else "vision_backbone_only",
        "vision_module_path": path,
        "vision_module_class": type(tower).__name__,
        "n_blocks": len(blocks),
        "block_class": type(blocks[0]).__name__,
        "tower_params": total,
        "params_per_block": per_block,
    }

    if args.unfreeze_last is not None:
        expect = args.expect_blocks or None
        record = VF.partial_freeze_vision(
            model, args.unfreeze_last, expect_blocks=expect
        )
        payload["freeze"] = record
        print("\n=== partial freeze ===")
        print(f"  frozen blocks     {record['frozen_blocks'][0]}-"
              f"{record['frozen_blocks'][-1]}" if record["frozen_blocks"]
              else "  frozen blocks     none")
        print(f"  trainable blocks  {record['trainable_blocks'][0]}-"
              f"{record['trainable_blocks'][-1]}")
        print(f"  trainable params  {record['tower_trainable_params'] / 1e6:.1f} M")
        print(f"  frozen params     {record['tower_frozen_params'] / 1e6:.1f} M")
        payload["trainable"] = VF.trainable_report(model)
        payload["trainable"].pop("trainable_parameter_names", None)

    if args.gradient_check:
        assert args.unfreeze_last is not None, (
            "--gradient-check needs --unfreeze-last: there is nothing to check "
            "the gradients of until the freeze has been applied"
        )
        payload["gradient_check"] = _gradient_check(model, tower, args.unfreeze_last)

    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        dest = out / "vision_block_map.json"
        dest.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"\nwrote {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
