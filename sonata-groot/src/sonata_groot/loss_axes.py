"""Per-axis decomposition of the flow-matching loss.

Why
---
`docs/OVERNIGHT_REPORT.md` measures per-step `state_delta` std at
0.021 / 0.036 / **0.368** mm for x / y / z. The contact axis moves roughly 17x
further per step than either in-plane axis, so a single L2 over the
9-dimensional action *looks* like it must be a z regressor wearing a trenchcoat,
and one scalar in the training log cannot tell you whether it is.

**But the loss does not see millimetres.** Actions are temporally z-scored
before they reach it (`normalize.py`): the statistics have shape
`(horizon, n_dims)`, so every axis is divided by its own per-step spread and
arrives at unit variance. The 17x is removed by construction. The flow-matching
target is `velocity = actions - noise` with unit-Gaussian noise, which equalises
the per-axis target variance further still. So the 17:1 gradient dominance is a
property of the raw data, not -- on the face of it -- of the objective as
currently trained.

That is a claim worth measuring rather than believing, and measuring it is what
this module is for. It is **diagnostic by default**: at the default weights the
scalar handed to the optimiser is the original tensor, returned untouched and
not recomputed, so installing this cannot move a training curve. What it adds is
three numbers per logging step:

    train_loss_in_plane     dims 0, 1     x and y, the sweep plane
    train_loss_contact      dim  2        z, the probe axis
    train_loss_rotation     dims 3..8     the 6D rotation block

plus `train_loss_contact_over_in_plane`, which is the 17:1 claim stated as the
one number the decision actually turns on.

**Read the rotation term on its own scale.** GR00T-H normalises xyz and passes
the rot6d block through UNCHANGED ("rot6d is already bounded",
`state_action_processor.py:816`), which is why `meta/temporal_stats.json` is
`(horizon, 3)` and not `(horizon, 9)`. So `in_plane` and `contact` are z-scored
quantities and `rotation` is not: the first two are comparable to each other,
the third is comparable only to itself across runs. Do not read
`rotation > contact` as "rotation is the bigger problem".

If the three land within a factor of ~2 of each other, the objective is already
balanced and reweighting it would be a fix for a bug that is not there. If
`contact` really does dominate, `weights:` turns this module into an
intervention -- one that can be attributed, because the unweighted run it is
compared against differs from it in exactly one place.

Weights
-------
`in_plane`, `contact` and `rotation` scale each group's contribution to the
*same* global denominator GR00T-H already uses, so at 1.0/1.0/1.0 the sum
telescopes back to the original objective exactly rather than approximately.
Anything else is a deviation from the published recipe and
`train.recipe_deviations` records it in `runconfig.json`.

Where the patch goes
--------------------
Same reasoning as `us_augment.install`, and the same constraint: GR00T-H's
config surface has no field for this, and `Config.load_dict` raises on fields it
does not define. So two symbols are patched, both imported lazily so this module
still loads on a laptop with no torch:

`Gr00tN1d7ActionHead.forward`
    computes the decomposition and attaches it to the dict it already returns.
    Flat tensor keys, matching the `action_loss` key already there -- a nested
    dict would go through `nested_detach` on the eval path and there is no
    reason to find out how that behaves.

`Gr00tTrainer.compute_loss`
    reads those keys back and logs them, gathered across ranks, on exactly the
    schedule and through exactly the call the trainer already uses for
    `train_accuracy` (`trainer.py:340`).
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Any, Mapping

from . import actions as A


logger = logging.getLogger(__name__)


CONTACT_DIM = 2
"""z in the robot base frame -- the axis the probe presses along.

`contract.ACTION_SPEC` fixes the model's action layout as REL_XYZ_ROT6D in the
base frame: dims 0..2 translation, dims 3..8 the 6D rotation. Configurable
anyway, because "the contact axis is z" is a fact about this rig's mounting and
not about the representation.
"""

GROUP_NAMES = ("in_plane", "contact", "rotation")
"""The groups that get a weight and a log line. `other` gets neither."""

OUTPUT_PREFIX = "sonata_axis_loss_"
"""Key prefix under which the action head hands components to the trainer."""

EPS = 1e-6
"""GR00T-H's own denominator guard (`gr00t_n1d7.py:289`), matched exactly."""


def axis_groups(n_dims: int, contact_axis: int = CONTACT_DIM) -> dict[str, list[int]]:
    """Partition the model's action dimensions. Exhaustive, and deliberately so.

    `other` collects the padding columns GR00T-H adds beyond our 9 --
    `processing_gr00t_n1d7.py:554` masks them to zero, so they contribute
    nothing, but they are carried anyway because then the groups *reconstruct*
    the original loss instead of approximating it. A decomposition that silently
    drops columns is one nobody can check, and the check is the whole point.
    """
    assert n_dims >= A.RELATIVE_DIM, (
        f"action dim {n_dims} is smaller than the {A.RELATIVE_DIM}-dim "
        f"REL_XYZ_ROT6D layout this decomposition assumes"
    )
    assert 0 <= contact_axis < A.XYZ_DIM, (
        f"contact_axis {contact_axis} is not a translation dimension "
        f"(0..{A.XYZ_DIM - 1})"
    )
    return {
        "in_plane": [d for d in range(A.XYZ_DIM) if d != contact_axis],
        "contact": [contact_axis],
        "rotation": list(range(A.XYZ_DIM, A.RELATIVE_DIM)),
        "other": list(range(A.RELATIVE_DIM, n_dims)),
    }


def group_means(action_loss, action_mask, groups: Mapping[str, list[int]]) -> dict[str, Any]:
    """Mean masked element per group -- the number to LOG.

    Each group is divided by *its own* mask sum: "mean squared velocity error
    per predicted element on this axis". This is deliberately **not** each
    group's share of the total loss, which uses one global denominator and
    would just restate the group sizes (2 : 1 : 6).

    `in_plane` and `contact` are directly comparable -- both are temporally
    z-scored. `rotation` is NOT on that scale: GR00T-H leaves rot6d
    unnormalised. Compare it across runs, never against the other two.

    Works unchanged on numpy arrays and torch tensors: advanced indexing on the
    last axis, `.sum()`, and a scalar division are all either one supports.
    Empty groups are skipped rather than reported as 0/0.
    """
    out: dict[str, Any] = {}
    for name, dims in groups.items():
        if not dims:
            continue
        out[name] = action_loss[..., dims].sum() / (action_mask[..., dims].sum() + EPS)
    return out


def weighted_total(
    action_loss,
    action_mask,
    groups: Mapping[str, list[int]],
    weights: Mapping[str, float],
    original=None,
):
    """The scalar handed to the optimiser.

    Every group is divided by the *same* denominator -- the global mask sum
    GR00T-H uses at `gr00t_n1d7.py:289` -- so at all-1.0 weights the sum
    telescopes back to exactly the original objective. That identity is what
    makes an unweighted install a no-op and a weighted one a single,
    attributable change.

    When no weight departs from 1.0 and `original` is given, `original` is
    returned untouched: not recomputed, not re-summed. Floating-point addition
    is not associative, and a diagnostic must not shift the loss in the seventh
    decimal place and then get blamed for a different curve. Pass
    `original=None` to force the recomputation (the tests do, to check that the
    two agree).
    """
    if original is not None and is_neutral(weights):
        return original
    total = None
    denom = action_mask.sum() + EPS
    for name, dims in groups.items():
        if not dims:
            continue
        term = float(weights.get(name, 1.0)) * (action_loss[..., dims].sum() / denom)
        total = term if total is None else total + term
    assert total is not None, "no non-empty axis group -- nothing to sum"
    return total


def is_neutral(weights: Mapping[str, float]) -> bool:
    """True when every weight is exactly 1.0, i.e. the loss is unchanged.

    Exact equality on purpose. A weight of 0.999999 is someone's intervention
    and must not be silently rounded into "no deviation" in `runconfig.json`.
    """
    return all(float(w) == 1.0 for w in weights.values())


@dataclass(frozen=True)
class AxisLossConfig:
    """A `loss_axes:` block from train.yaml."""

    in_plane: float = 1.0
    contact: float = 1.0
    rotation: float = 1.0
    contact_axis: int = CONTACT_DIM
    log_prefix: str = "train_loss_"

    def __post_init__(self) -> None:
        for name in GROUP_NAMES:
            w = float(getattr(self, name))
            assert w >= 0.0 and w == w and w != float("inf"), (
                f"{name} weight {w} must be finite and non-negative"
            )
        assert 0 <= int(self.contact_axis) < A.XYZ_DIM, (
            f"contact_axis {self.contact_axis} is not a translation dimension"
        )

    @property
    def weights(self) -> dict[str, float]:
        """Per-group weights, including the `other` padding group at 1.0.

        `other` is never weighted: it is masked to zero, so scaling it would be
        scaling nothing while making the telescoping identity untrue.
        """
        return {
            "in_plane": float(self.in_plane),
            "contact": float(self.contact),
            "rotation": float(self.rotation),
            "other": 1.0,
        }

    @property
    def neutral(self) -> bool:
        """True when this config only reports and never changes the loss."""
        return is_neutral({k: v for k, v in self.weights.items() if k in GROUP_NAMES})

    def to_dict(self) -> dict[str, Any]:
        return {"in_plane": float(self.in_plane), "contact": float(self.contact),
                "rotation": float(self.rotation),
                "contact_axis": int(self.contact_axis),
                "log_prefix": str(self.log_prefix)}


def config_from_dict(cfg: dict[str, Any] | None) -> AxisLossConfig | None:
    """Build from a train.yaml `loss_axes:` block. None when disabled.

    Unknown keys raise. A typo in a weight name would otherwise train at the
    default while the config file claims an intervention, and the run would be
    filed under the wrong arm of the comparison.
    """
    if not cfg or not cfg.get("enabled"):
        return None
    known = {f: cfg[f] for f in AxisLossConfig.__dataclass_fields__ if f in cfg}
    unknown = set(cfg) - set(known) - {"enabled"}
    assert not unknown, (
        f"unknown loss_axes keys {sorted(unknown)} -- a typo here would train "
        f"at the default weights while the config claims otherwise"
    )
    return AxisLossConfig(**known)


def install(cfg: AxisLossConfig | None) -> dict[str, Any]:
    """Patch the action head and the trainer. Call before `experiment.run`.

    Returns a record for the run log; a no-op record when `cfg` is None.
    Idempotent -- a second call reports `already` and patches nothing, so a
    co-training launch that registers two embodiments cannot double-wrap.
    """
    if cfg is None:
        return {"installed": False}

    from gr00t.experiment.trainer import Gr00tTrainer
    from gr00t.model.gr00t_n1d7.gr00t_n1d7 import Gr00tN1d7ActionHead

    original_forward = Gr00tN1d7ActionHead.forward
    if getattr(original_forward, "_sonata_axis_patched", False):
        return {"installed": True, "already": True, "config": cfg.to_dict()}

    def patched_forward(self, backbone_output, action_input):
        out = original_forward(self, backbone_output, action_input)
        action_loss = out.get("action_loss") if hasattr(out, "get") else None
        action_mask = out.get("action_mask") if action_loss is not None else None
        if action_loss is None or action_mask is None:
            return out
        groups = axis_groups(int(action_loss.shape[-1]), int(cfg.contact_axis))
        for name, value in group_means(action_loss, action_mask, groups).items():
            if name in GROUP_NAMES:
                out[OUTPUT_PREFIX + name] = value
        if not cfg.neutral:
            out["loss"] = weighted_total(
                action_loss, action_mask, groups, cfg.weights, out["loss"]
            )
        return out

    patched_forward._sonata_axis_patched = True   # type: ignore[attr-defined]
    Gr00tN1d7ActionHead.forward = patched_forward

    original_compute_loss = Gr00tTrainer.compute_loss

    def patched_compute_loss(self, model, inputs, return_outputs=False,
                             num_items_in_batch=None):
        loss, outputs = original_compute_loss(
            self, model, inputs, return_outputs=True,
            num_items_in_batch=num_items_in_batch,
        )
        # Same gate, same gather, same `self.log` the trainer already uses for
        # train_accuracy. Gathering matters: without it a multi-GPU run logs
        # rank 0's batch and calls it the epoch.
        if self.state.global_step % self.args.logging_steps == 0 and model.training:
            scalars: dict[str, float] = {}
            for name in GROUP_NAMES:
                value = outputs.get(OUTPUT_PREFIX + name)
                if value is None:
                    continue
                # reshape(1), not the bare 0-dim scalar: `_nested_gather`
                # ends in `torch.cat(..., dim=0)`, and whether a 0-dim tensor
                # survives that is a transformers-version detail. One
                # dimension makes it a non-question.
                scalars[cfg.log_prefix + name] = float(
                    self._nested_gather(value.detach().reshape(1)).mean().item()
                )
            in_plane = scalars.get(cfg.log_prefix + "in_plane")
            contact = scalars.get(cfg.log_prefix + "contact")
            if in_plane is not None and contact is not None:
                scalars[cfg.log_prefix + "contact_over_in_plane"] = contact / (
                    in_plane + 1e-12
                )
            if scalars and self.args.local_rank in (-1, 0):
                self.log(scalars)
        return (loss, outputs) if return_outputs else loss

    patched_compute_loss._sonata_axis_patched = True  # type: ignore[attr-defined]
    Gr00tTrainer.compute_loss = patched_compute_loss

    return {
        "installed": True,
        "config": cfg.to_dict(),
        "changes_loss": not cfg.neutral,
        "patched": [
            "gr00t_n1d7.Gr00tN1d7ActionHead.forward",
            "trainer.Gr00tTrainer.compute_loss",
        ],
    }
