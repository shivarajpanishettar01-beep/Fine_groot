"""Selective visual adaptation: unfreeze only the last N vision blocks.

Why this exists
---------------
GR00T-H's trainability surface for the vision tower is one boolean.
`Qwen3Backbone.set_trainable_parameters` either trains every parameter of
`model.visual` (`tune_visual: true`) or none of them (`false`). There is no
per-block setting -- the LLM side has `tune_top_llm_layers`, the vision side has
nothing equivalent.

The V1 adaptation-depth experiment needs exactly that missing knob: blocks 0-19
frozen, blocks 20-23 trained, everything else (language model, deepstack
mergers, the final patch merger) untouched. `tune_visual: true` is 316 M
trainable parameters and the wrong experiment; this module turns it into the
~50 M that the last four blocks actually hold.

How it works
------------
`install()` wraps `Qwen3Backbone.set_trainable_parameters`, which GR00T-H calls
once, inside `Qwen3Backbone.__init__`. That is the safest point available:

- it is after the tower exists and its weights are loaded, so the module tree
  can be discovered rather than assumed;
- it is before `Gr00tTrainer` is constructed, and HuggingFace's
  `create_optimizer` reads `requires_grad` at that moment, so the parameter
  groups follow from the freeze with no second mechanism to keep in sync;
- it needs no new key in GR00T-H's own config parser, which rejects fields it
  does not define.

The profile must still set `tune_visual: true`. The wrapper re-freezes on top of
whatever the original did, so starting from "all trainable" and subtracting is
the only ordering that leaves the last four blocks on; starting from `false`
would leave the tower in `eval()` mode via `set_frozen_modules_to_eval_mode` and
contradict itself. (`eval()` vs `train()` is measurably a no-op for this tower
-- `Qwen3VLVisionModel` contains no Dropout and no BatchNorm -- but the flag
also gates that call, so the honest setting is the one that matches what trains.)

Nothing here changes the architecture, the tensor shapes, the action
representation or the forward interface. It changes `requires_grad` on
parameters that already exist.

No torch import at module scope.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# The vision tower of nvidia/Cosmos-Reason2-2B (Qwen3-VL, `depth: 24`). Asserted
# rather than trusted: "the last four blocks" means something different on a
# tower of another depth, and silently reinterpreting it would make V1
# incomparable to any later V2/V3 without anyone noticing.
EXPECTED_VISION_BLOCKS = 24


@dataclass(frozen=True)
class VisualFreezeConfig:
    """A `visual_freeze:` block from train.yaml."""

    unfreeze_last_n: int
    expect_blocks: int | None = EXPECTED_VISION_BLOCKS
    # Capture per-block gradient norms for this many optimizer steps and write
    # them to diagnostics/gradient_check.json. `requires_grad=True` and
    # optimizer membership are both necessary and neither shows that the graph
    # actually reaches the block -- only a non-zero gradient does. Cheap
    # (a few norms per step) and it stays on for the long run, so the record
    # exists whether or not anyone thought to look.
    grad_check_steps: int = 3
    # Multiplier on the base learning rate for the unfrozen vision blocks.
    # 1.0 means one optimizer group and HuggingFace's default construction,
    # byte-identical to every previous run. Anything else adds a second group;
    # see `install` for why that is opt-in rather than a default.
    lr_scale: float = 1.0

    def __post_init__(self) -> None:
        assert self.unfreeze_last_n > 0, (
            "visual_freeze.unfreeze_last_n must be positive; to freeze the "
            "whole tower set tune_visual: false and drop this block"
        )
        if self.expect_blocks is not None:
            assert 0 < self.unfreeze_last_n <= self.expect_blocks, (
                f"unfreeze_last_n={self.unfreeze_last_n} exceeds the "
                f"{self.expect_blocks} blocks this tower is expected to have"
            )
        assert self.lr_scale > 0, "visual_freeze.lr_scale must be positive"
        assert self.grad_check_steps >= 0, (
            "visual_freeze.grad_check_steps must not be negative"
        )


def config_from_dict(cfg: dict[str, Any] | None) -> VisualFreezeConfig | None:
    """Build from a train.yaml block. None when absent or disabled."""
    if not cfg or not cfg.get("enabled"):
        return None
    known = {f: cfg[f] for f in VisualFreezeConfig.__dataclass_fields__ if f in cfg}
    unknown = set(cfg) - set(known) - {"enabled"}
    assert not unknown, (
        f"unknown visual_freeze keys {sorted(unknown)} -- a typo here would "
        f"train a different set of blocks than the config claims"
    )
    assert "unfreeze_last_n" in known, (
        "visual_freeze.unfreeze_last_n is required when enabled"
    )
    return VisualFreezeConfig(**known)


# --------------------------------------------------------------------------
# Discovery -- never assume the module path
# --------------------------------------------------------------------------


def find_vision_tower(model: Any) -> tuple[str, Any, Any]:
    """Locate the vision tower and its ordered block list on a live model.

    Returns `(dotted_name, tower_module, blocks_modulelist)`. The name is
    relative to whatever was passed in, so it reads as
    `backbone.model.model.visual` from the top-level Gr00tN1d7 and
    `model.model.visual` from the backbone.

    Discovery, not a hard-coded path: the tower is the module named `*visual`
    (or `*vision_model`/`*vision_tower`) that owns a non-empty `ModuleList`
    called `blocks` or `layers`. Raises when zero or several match, because
    both mean the assumption behind this module no longer holds and freezing
    the wrong thing is worse than stopping.
    """
    import torch.nn as nn

    candidates: list[tuple[str, Any, Any]] = []
    for name, module in model.named_modules():
        leaf = name.rsplit(".", 1)[-1]
        if leaf not in ("visual", "vision_model", "vision_tower"):
            continue
        for attr in ("blocks", "layers"):
            blocks = getattr(module, attr, None)
            if isinstance(blocks, nn.ModuleList) and len(blocks) > 0:
                candidates.append((name, module, blocks))
                break

    if not candidates:
        seen = [n for n, _ in model.named_modules()
                if "vis" in n.rsplit(".", 1)[-1].lower()]
        raise RuntimeError(
            "could not locate a vision tower with an ordered block list on "
            f"this model. Modules whose leaf name mentions vision: {seen or '(none)'}. "
            "The backbone has changed shape -- map it with "
            "scripts/inspect_vision_blocks.py before changing this."
        )
    if len(candidates) > 1:
        raise RuntimeError(
            "several vision towers matched, so 'the last four blocks' is "
            f"ambiguous: {[c[0] for c in candidates]}. Stop and decide which "
            "one the experiment means."
        )
    return candidates[0]


# --------------------------------------------------------------------------
# The freeze itself
# --------------------------------------------------------------------------


def partial_freeze_vision(
    model: Any,
    n_unfreeze: int,
    *,
    expect_blocks: int | None = EXPECTED_VISION_BLOCKS,
) -> dict[str, Any]:
    """Freeze the whole vision tower, then unfreeze its last `n_unfreeze` blocks.

    Everything outside the tower is left exactly as the caller set it -- the
    language model, the projector and the action head are not touched here.
    Inside the tower, `patch_embed`, `pos_embed`, `merger` and the three
    `deepstack_merger_list` mergers stay frozen: the deepstack taps read blocks
    5/11/17, all of which are frozen, so those three paths into the LLM are
    bit-identical to the frozen-vision control and only the block-23 output
    changes. That is what makes this one variable.

    Returns a record for the run manifest.
    """
    name, tower, blocks = find_vision_tower(model)
    n_blocks = len(blocks)

    if expect_blocks is not None and n_blocks != expect_blocks:
        raise RuntimeError(
            f"vision tower {name} has {n_blocks} blocks, not the expected "
            f"{expect_blocks}. 'last {n_unfreeze}' would mean a different "
            f"fraction of the tower than the experiment was designed around. "
            f"Stop, confirm the backbone, and set visual_freeze.expect_blocks "
            f"deliberately if the new depth is correct."
        )
    assert 0 < n_unfreeze <= n_blocks, (
        f"cannot unfreeze the last {n_unfreeze} of {n_blocks} blocks"
    )

    for p in tower.parameters():
        p.requires_grad = False
    for block in blocks[-n_unfreeze:]:
        for p in block.parameters():
            p.requires_grad = True

    frozen_idx = list(range(n_blocks - n_unfreeze))
    trainable_idx = list(range(n_blocks - n_unfreeze, n_blocks))

    tower_trainable = sum(p.numel() for p in tower.parameters() if p.requires_grad)
    tower_frozen = sum(p.numel() for p in tower.parameters() if not p.requires_grad)
    blocks_trainable = sum(
        p.numel() for i in trainable_idx for p in blocks[i].parameters()
    )

    # The two numbers must agree: anything trainable in the tower that is not
    # in the last N blocks is a leak, and it would be invisible in the loss.
    assert tower_trainable == blocks_trainable, (
        f"{tower_trainable - blocks_trainable} trainable parameters inside "
        f"{name} are outside blocks {trainable_idx} -- the freeze leaked"
    )

    record = {
        "vision_module_path": name,
        "vision_module_class": type(tower).__name__,
        "block_list_class": type(blocks).__name__,
        "n_blocks": n_blocks,
        "n_unfreeze": n_unfreeze,
        "frozen_blocks": frozen_idx,
        "trainable_blocks": trainable_idx,
        "tower_trainable_params": tower_trainable,
        "tower_frozen_params": tower_frozen,
    }
    logger.info(
        "visual freeze: %s has %d blocks; %s frozen, %s trainable "
        "(%.1f M of %.1f M tower parameters)",
        name, n_blocks,
        f"{frozen_idx[0]}-{frozen_idx[-1]}" if frozen_idx else "none",
        f"{trainable_idx[0]}-{trainable_idx[-1]}",
        tower_trainable / 1e6, (tower_trainable + tower_frozen) / 1e6,
    )
    return record


def exempt_trainable_blocks_from_checkpointing(model: Any) -> dict[str, Any]:
    """Turn gradient checkpointing OFF on the vision blocks that train.

    THIS IS LOAD-BEARING, and it is the defect the gradient check caught on the
    first smoke run. `Qwen3VLVisionBlock` is a `GradientCheckpointingLayer`, so
    `gradient_checkpointing: true` wraps every block in
    `torch.utils.checkpoint` with `use_reentrant=True` (HuggingFace's default
    when `gradient_checkpointing_kwargs` is unset, which GR00T-H never sets).
    Reentrant checkpointing decides whether to build a backward graph from
    whether an *input tensor* requires grad -- and the input here is
    `pixel_values`, which never does. The recomputed forward therefore produces
    no gradient for the block's parameters, silently:

        UserWarning: None of the inputs have requires_grad=True.
                     Gradients will be None

    The run trains, the loss falls, `requires_grad` is True, the optimizer
    holds all 48 tensors -- and the vision blocks never move. It would have
    looked like a clean null result for the V1 hypothesis.

    The fix is scoped to the blocks that actually train: they are the only ones
    whose activations are needed, so exempting them costs a few MB (a vision
    block at batch 4, two streams, 224x392, is ~670 tokens x 1024 dims) and
    nothing else in the model changes. Blocks 0-19 stay checkpointed; backward
    never enters them.

    The alternative -- `gradient_checkpointing_kwargs={"use_reentrant": False}`
    -- would work too, but it changes checkpointing for the LLM and the action
    head as well, which is a second variable in a one-variable experiment.

    Must be called AFTER `Trainer` enables checkpointing (transformers calls
    `gradient_checkpointing_enable` at the top of `_inner_training_loop`, then
    fires `on_train_begin`), which is why this is a callback and not part of
    `partial_freeze_vision`.
    """
    name, _tower, blocks = find_vision_tower(model)
    exempted: list[int] = []
    still_on: list[int] = []
    for i, block in enumerate(blocks):
        trainable = any(p.requires_grad for p in block.parameters())
        if not trainable:
            if getattr(block, "gradient_checkpointing", False):
                still_on.append(i)
            continue
        if getattr(block, "gradient_checkpointing", False):
            block.gradient_checkpointing = False
            exempted.append(i)
    if exempted:
        logger.info(
            "gradient checkpointing disabled on trainable vision blocks %s "
            "(reentrant checkpointing would silently drop their parameter "
            "gradients); %d frozen blocks remain checkpointed",
            exempted, len(still_on),
        )
    return {
        "vision_module_path": name,
        "exempted_blocks": exempted,
        "still_checkpointed_blocks": still_on,
    }


# --------------------------------------------------------------------------
# Diagnostics
# --------------------------------------------------------------------------


def trainable_report(model: Any, *, top_level_depth: int = 4) -> dict[str, Any]:
    """Which parameters train, grouped by module prefix.

    Depth 4 because that is where the interesting boundary sits on this model:
    `backbone.model.model.visual` separates from `action_head`, and inside the
    tower each block gets its own row (`...visual.blocks.20`). The prefix never
    consumes the tensor's own name, so a shallow parameter like
    `action_head.weight` groups under `action_head` rather than under itself.

    `requires_grad=True` being correct is necessary and not sufficient -- see
    `optimizer_report` for the half that actually decides what moves.
    """
    groups: dict[str, dict[str, int]] = {}
    trainable_names: list[str] = []
    total = trainable = 0
    for name, p in model.named_parameters():
        parts = name.split(".")
        prefix = ".".join(parts[: min(top_level_depth, len(parts) - 1)]) or name
        g = groups.setdefault(prefix, {"trainable": 0, "frozen": 0,
                                       "n_trainable_tensors": 0})
        total += p.numel()
        if p.requires_grad:
            trainable += p.numel()
            g["trainable"] += p.numel()
            g["n_trainable_tensors"] += 1
            trainable_names.append(name)
        else:
            g["frozen"] += p.numel()
    return {
        "total_params": total,
        "trainable_params": trainable,
        "frozen_params": total - trainable,
        "trainable_fraction": trainable / total if total else 0.0,
        "by_module": dict(sorted(groups.items())),
        "trainable_parameter_names": trainable_names,
    }


def optimizer_report(model: Any, optimizer: Any) -> dict[str, Any]:
    """What the optimizer will actually step, by name.

    Parameters are matched by identity against `model.named_parameters()`, so
    this reports membership as the optimizer sees it rather than as the config
    hoped. The checks that matter: every `requires_grad` parameter is present,
    and no frozen one is.
    """
    by_id = {id(p): n for n, p in model.named_parameters()}
    requires_grad = {n for n, p in model.named_parameters() if p.requires_grad}

    groups: list[dict[str, Any]] = []
    in_optimizer: set[str] = set()
    for gi, group in enumerate(optimizer.param_groups):
        names = [by_id.get(id(p), "<not a model parameter>") for p in group["params"]]
        in_optimizer.update(n for n in names if n in by_id.values())
        groups.append({
            "index": gi,
            "lr": group.get("lr"),
            "weight_decay": group.get("weight_decay"),
            "n_tensors": len(group["params"]),
            "n_params": sum(p.numel() for p in group["params"]),
            "parameter_names": names,
        })

    missing = sorted(requires_grad - in_optimizer)
    leaked = sorted(in_optimizer - requires_grad)
    return {
        "optimizer_class": type(optimizer).__name__,
        "n_groups": len(groups),
        "groups": groups,
        "trainable_not_in_optimizer": missing,
        "frozen_in_optimizer": leaked,
        "ok": not missing and not leaked,
    }


def gradient_report(model: Any, *, unfreeze_last_n: int | None = None) -> dict[str, Any]:
    """Per-vision-block gradient norms after a backward pass, plus the heads.

    Run this after at least one real training step. A frozen block reports
    `null`; a trainable block that also reports `null` or 0.0 means the graph
    does not reach it and the experiment is not running, whatever the parameter
    report says.
    """
    name, tower, blocks = find_vision_tower(model)
    n_blocks = len(blocks)
    n_unfreeze = unfreeze_last_n if unfreeze_last_n is not None else sum(
        1 for b in blocks if any(p.requires_grad for p in b.parameters())
    )

    def _norm(module: Any) -> float | None:
        total = 0.0
        seen = False
        for p in module.parameters():
            if p.grad is not None:
                total += float(p.grad.detach().float().pow(2).sum().item())
                seen = True
        return total**0.5 if seen else None

    per_block = []
    for i, block in enumerate(blocks):
        trainable = any(p.requires_grad for p in block.parameters())
        per_block.append({
            "block": i,
            "requires_grad": trainable,
            "grad_norm": _norm(block),
        })

    others: dict[str, Any] = {}
    for label, path in (
        ("language_model", "backbone.model.model.language_model"),
        ("action_head", "action_head"),
    ):
        module = model
        try:
            for part in path.split("."):
                module = getattr(module, part)
        except AttributeError:
            continue
        others[label] = {
            "requires_grad_any": any(p.requires_grad for p in module.parameters()),
            "grad_norm": _norm(module),
        }

    frozen = [b for b in per_block if not b["requires_grad"]]
    warm = [b for b in per_block if b["requires_grad"]]
    checks = {
        "frozen_blocks_have_no_grad": all(
            b["grad_norm"] in (None, 0.0) for b in frozen
        ),
        "trainable_blocks_have_grad": bool(warm) and all(
            b["grad_norm"] is not None and b["grad_norm"] > 0.0 for b in warm
        ),
        "expected_trainable_blocks": list(range(n_blocks - n_unfreeze, n_blocks)),
        "observed_trainable_blocks": [b["block"] for b in warm],
    }
    checks["blocks_as_configured"] = (
        checks["expected_trainable_blocks"] == checks["observed_trainable_blocks"]
    )
    checks["pass"] = all(
        checks[k] for k in
        ("frozen_blocks_have_no_grad", "trainable_blocks_have_grad",
         "blocks_as_configured")
    )
    return {
        "vision_module_path": name,
        "n_blocks": n_blocks,
        "per_block": per_block,
        "other_modules": others,
        "checks": checks,
    }


def write_reports(
    model: Any,
    optimizer: Any | None,
    out_dir: str | Path,
    *,
    freeze_record: dict[str, Any] | None = None,
) -> dict[str, Path]:
    """Write `trainable_parameter_report.json` and, when the optimizer exists,
    `optimizer_parameter_report.json` into `out_dir`.

    Written before the first step, like `runconfig.json`, so a run that dies at
    step 3 still says what it was training.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    payload = trainable_report(model)
    if freeze_record:
        payload["visual_freeze"] = freeze_record
    path = out / "trainable_parameter_report.json"
    path.write_text(json.dumps(payload, indent=2) + "\n")
    written["trainable"] = path

    if optimizer is not None:
        path = out / "optimizer_parameter_report.json"
        path.write_text(json.dumps(optimizer_report(model, optimizer), indent=2) + "\n")
        written["optimizer"] = path
    return written


# --------------------------------------------------------------------------
# Installation
# --------------------------------------------------------------------------


def install(cfg: VisualFreezeConfig | None) -> dict[str, Any]:
    """Patch `Qwen3Backbone.set_trainable_parameters`. Call before `experiment.run`.

    Returns a record; a no-op when `cfg` is None.

    Two patches, both idempotent:

    1. `Qwen3Backbone.set_trainable_parameters` -- runs the original, then
       applies the partial freeze. This is inside `Qwen3Backbone.__init__`, so
       it is the first moment the tower exists and it is well before the
       optimizer is built.
    2. `Gr00tTrainer.__init__` -- only when `lr_scale != 1.0`, to add a second
       optimizer group for the unfrozen blocks. At the default 1.0 this patch
       is not installed at all and HuggingFace's own `create_optimizer` runs
       untouched, so the optimizer of a V1 run is constructed exactly the way
       every previous run's was. A separate learning rate for pretrained blocks
       is defensible, but it is a second variable, and V1 is asking about one.

    The freeze record is stashed on the module (`last_record`) so the entry
    point can fold it into the run manifest without threading a return value
    through GR00T-H.
    """
    if cfg is None:
        return {"installed": False}

    import gr00t.model.modules.qwen3_backbone as QB

    original = QB.Qwen3Backbone.set_trainable_parameters
    if getattr(original, "_sonata_visual_freeze_patched", False):
        return {"installed": True, "already": True}

    def patched(self, tune_llm, tune_visual, tune_top_llm_layers):  # type: ignore[no-untyped-def]
        original(self, tune_llm, tune_visual, tune_top_llm_layers)
        assert tune_visual, (
            "visual_freeze is enabled but tune_visual is false. GR00T-H would "
            "have frozen the whole tower and left it in eval() mode, and this "
            "patch would then unfreeze four blocks that the backbone still "
            "believes are frozen. Set tune_visual: true in the profile."
        )
        record = partial_freeze_vision(
            self, cfg.unfreeze_last_n, expect_blocks=cfg.expect_blocks
        )
        record["lr_scale"] = cfg.lr_scale
        install.last_record = record  # type: ignore[attr-defined]

    patched._sonata_visual_freeze_patched = True  # type: ignore[attr-defined]
    QB.Qwen3Backbone.set_trainable_parameters = patched  # type: ignore[assignment]

    record: dict[str, Any] = {
        "installed": True,
        "unfreeze_last_n": cfg.unfreeze_last_n,
        "expect_blocks": cfg.expect_blocks,
        "lr_scale": cfg.lr_scale,
        "patched": ["Qwen3Backbone.set_trainable_parameters"],
    }

    if cfg.lr_scale != 1.0:
        record["patched"].append("Gr00tTrainer.create_optimizer (separate vision LR group)")
        _install_vision_lr_group(cfg.lr_scale)

    record["patched"].append("Gr00tTrainer.__init__ (diagnostics callback)")
    _install_report_callback(cfg)
    return record


def _install_report_callback(cfg: VisualFreezeConfig) -> None:
    """Dump both parameter reports into `<output_dir>/diagnostics/` at step 0.

    `on_train_begin` rather than `__init__`: HuggingFace builds the optimizer
    lazily inside `train()`, so it is the first callback where optimizer
    membership is a fact rather than a prediction. Still before the first step,
    which is the point -- a run that dies early leaves the evidence behind.

    Never raises. A diagnostic that kills a training run is a diagnostic
    somebody deletes.
    """
    import gr00t.experiment.trainer as T

    original_init = T.Gr00tTrainer.__init__
    if getattr(original_init, "_sonata_visual_freeze_reports", False):
        return

    from transformers import TrainerCallback

    class _ReportCallback(TrainerCallback):
        def __init__(self) -> None:
            self._grad_steps: list[dict[str, Any]] = []

        def on_train_begin(self, args, state, control, **kwargs):  # noqa: D102
            if args.local_rank not in (-1, 0):
                return control
            try:
                model = kwargs.get("model")
                optimizer = kwargs.get("optimizer")
                # Before the first forward, and after the Trainer has switched
                # checkpointing on. Without this the last N blocks get no
                # gradients at all -- see the function's docstring.
                ckpt = exempt_trainable_blocks_from_checkpointing(model)
                written = write_reports(
                    model,
                    optimizer,
                    Path(args.output_dir) / "diagnostics",
                    freeze_record={**(getattr(install, "last_record", None) or {}),
                                   "gradient_checkpointing": ckpt},
                )
                for label, path in written.items():
                    logger.info("wrote %s report -> %s", label, path)
                report = optimizer_report(model, optimizer) if optimizer else None
                if report and not report["ok"]:
                    logger.error(
                        "OPTIMIZER MEMBERSHIP MISMATCH: %d trainable parameters "
                        "absent, %d frozen parameters present. See "
                        "diagnostics/optimizer_parameter_report.json",
                        len(report["trainable_not_in_optimizer"]),
                        len(report["frozen_in_optimizer"]),
                    )
            except Exception as exc:  # noqa: BLE001 -- must not kill the run
                logger.error("visual_freeze diagnostics failed: %s: %s",
                             type(exc).__name__, exc)
            return control

        def on_train_end(self, args, state, control, **kwargs):  # noqa: D102
            # Peak VRAM, from inside the process that allocated it.
            # `sonata_groot.train.log_peak_memory` runs in the LAUNCHER, which
            # has no CUDA context of its own -- it has always reported 0.0 GiB
            # for a torchrun job, which is why nobody had this number.
            if args.local_rank not in (-1, 0):
                return control
            try:
                import torch

                if not torch.cuda.is_available():
                    return control
                gib = 2**30
                stats = {
                    "peak_allocated_gib": torch.cuda.max_memory_allocated() / gib,
                    "peak_reserved_gib": torch.cuda.max_memory_reserved() / gib,
                    "total_gib": torch.cuda.get_device_properties(0).total_memory / gib,
                    "global_step": int(state.global_step),
                }
                stats["headroom_gib"] = stats["total_gib"] - stats["peak_reserved_gib"]
                out = Path(args.output_dir) / "diagnostics"
                out.mkdir(parents=True, exist_ok=True)
                (out / "peak_memory.json").write_text(
                    json.dumps(stats, indent=2) + "\n"
                )
                logger.info(
                    "peak VRAM: allocated %.1f GiB, reserved %.1f GiB of "
                    "%.1f GiB (%.1f GiB headroom)",
                    stats["peak_allocated_gib"], stats["peak_reserved_gib"],
                    stats["total_gib"], stats["headroom_gib"],
                )
            except Exception as exc:  # noqa: BLE001 -- must not kill the run
                logger.error("peak memory report failed: %s: %s",
                             type(exc).__name__, exc)
            return control

        def on_pre_optimizer_step(self, args, state, control, **kwargs):  # noqa: D102
            # Fired after backward and BEFORE the gradients are cleared, which
            # is the only window where `p.grad` is the gradient of the step
            # about to be taken. With gradient accumulation it fires once per
            # optimizer step, over the accumulated gradient.
            if args.local_rank not in (-1, 0):
                return control
            if len(self._grad_steps) >= cfg.grad_check_steps:
                return control
            try:
                report = gradient_report(
                    kwargs.get("model"), unfreeze_last_n=cfg.unfreeze_last_n
                )
                report["global_step"] = int(state.global_step)
                self._grad_steps.append(report)
                out = Path(args.output_dir) / "diagnostics"
                out.mkdir(parents=True, exist_ok=True)
                passed = all(s["checks"]["pass"] for s in self._grad_steps)
                (out / "gradient_check.json").write_text(
                    json.dumps(
                        {"pass": passed,
                         "unfreeze_last_n": cfg.unfreeze_last_n,
                         "steps": self._grad_steps},
                        indent=2,
                    ) + "\n"
                )
                if not report["checks"]["pass"]:
                    logger.error(
                        "GRADIENT CHECK FAILED at step %s: %s. The last %d "
                        "blocks are not receiving the training signal, so this "
                        "run is not the experiment it claims to be. See "
                        "diagnostics/gradient_check.json",
                        state.global_step, report["checks"], cfg.unfreeze_last_n,
                    )
                else:
                    warm = [b for b in report["per_block"] if b["requires_grad"]]
                    logger.info(
                        "gradient check step %s: blocks %s have grad norms %s",
                        state.global_step, [b["block"] for b in warm],
                        [round(b["grad_norm"], 6) for b in warm],
                    )
            except Exception as exc:  # noqa: BLE001 -- must not kill the run
                logger.error("visual_freeze gradient check failed: %s: %s",
                             type(exc).__name__, exc)
            return control

    def patched_init(self, *args: Any, **kwargs: Any) -> None:
        original_init(self, *args, **kwargs)
        self.add_callback(_ReportCallback())

    patched_init._sonata_visual_freeze_reports = True  # type: ignore[attr-defined]
    T.Gr00tTrainer.__init__ = patched_init  # type: ignore[assignment]


def _install_vision_lr_group(lr_scale: float) -> None:
    """Split the unfrozen vision blocks into their own optimizer group.

    Rebuilds HuggingFace's own grouping rather than replacing the optimizer:
    `Trainer.get_decay_parameter_names` still decides who gets weight decay, and
    the vision blocks are then lifted out of those two groups into two more at
    `lr * lr_scale`. Same optimizer class, same kwargs, same decay rule -- the
    only difference is the learning rate on named parameters.
    """
    import gr00t.experiment.trainer as T

    original = T.Gr00tTrainer.create_optimizer
    if getattr(original, "_sonata_visual_lr_patched", False):
        return

    def create_optimizer(self):  # type: ignore[no-untyped-def]
        if self.optimizer is not None:
            return self.optimizer
        from transformers.trainer_pt_utils import get_parameter_names
        import torch.nn as nn

        model = self.model
        _, _, blocks = find_vision_tower(model)
        n_unfreeze = sum(1 for b in blocks if any(p.requires_grad for p in b.parameters()))
        vision_ids = {
            id(p) for b in blocks[len(blocks) - n_unfreeze:] for p in b.parameters()
        }
        decay = set(get_parameter_names(model, [nn.LayerNorm]))
        decay = {n for n in decay if "bias" not in n}

        buckets: dict[tuple[bool, bool], list[Any]] = {
            (v, d): [] for v in (False, True) for d in (False, True)
        }
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            buckets[(id(p) in vision_ids, name in decay)].append(p)

        base_lr = self.args.learning_rate
        groups = []
        for (is_vision, is_decay), params in buckets.items():
            if not params:
                continue
            groups.append({
                "params": params,
                "weight_decay": self.args.weight_decay if is_decay else 0.0,
                "lr": base_lr * lr_scale if is_vision else base_lr,
            })

        cls, kwargs = T.Gr00tTrainer.get_optimizer_cls_and_kwargs(self.args, model)
        kwargs.pop("params", None)
        kwargs.pop("lr", None)
        self.optimizer = cls(groups, lr=base_lr, **kwargs)
        logger.info(
            "vision LR group installed: %d groups, vision blocks at %.2e "
            "(%.3gx base %.2e)",
            len(groups), base_lr * lr_scale, lr_scale, base_lr,
        )
        return self.optimizer

    create_optimizer._sonata_visual_lr_patched = True  # type: ignore[attr-defined]
    T.Gr00tTrainer.create_optimizer = create_optimizer  # type: ignore[assignment]
