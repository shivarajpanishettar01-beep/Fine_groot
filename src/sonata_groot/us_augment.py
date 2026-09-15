"""Ultrasound-physics image augmentation, and the one place it can be installed.

### Why the stock augmentation is wrong for B-mode

The published recipe augments with `brightness 0.12, contrast 0.15,
saturation 0.15, hue 0.02` and `random_rotation_angle: 5`. On a greyscale
B-mode frame:

- **`saturation` and `hue` are no-ops.** Two of the four jitter knobs do
  nothing, so the effective augmentation is weaker than the recipe reports.
- **`random_rotation_angle: 5` is applied with `p=1.0`** (`A.Rotate(limit=5,
  p=1.0)`, image_augmentations.py:428) -- every training sample is rotated by a
  random angle in +-5 degrees. For a third-person camera that is harmless
  nuisance augmentation. For a probe-mounted imaging plane it is **label
  corruption**: the ultrasound image plane *is* the frame the action is
  expressed in, so rotating the image without rotating the action teaches the
  model that rotated anatomy maps to an unrotated displacement -- destroying the
  image-to-motion equivariance an ultrasound servoing policy exists to learn.

What varies in real ultrasound instead is the *acoustics*: scatterer
realisation, gain, time-gain compensation, dynamic range, and shadowing. Those
are the augmentations implemented here, following the ultrasound-specific
augmentation literature (Singla et al., *Speckle and Shadows*, PMLR 172;
*Revisiting Data Augmentation for Ultrasound Images*, arXiv:2501.13193).

### The sector mask constraint, which is specific to this project

`DATA-US-POS` is **three imaging domains**, separated by sector-mask IoU
0.99-1.00 within group and 0.58-0.77 across. The sector outline is therefore a
domain label the model can latch onto instead of learning anatomy. Every
augmentation here perturbs pixels *inside* the sector and leaves the mask
geometry untouched, so it attacks the shortcut rather than creating a new one.

### Status

Off by default. Enable per profile:

    us_augmentation:
      enabled: true
      speckle: 0.35
      tgc: 0.30
      shadow: 0.20
      dynamic_range: 0.30

This has **not** been shown to improve a policy yet -- it is an intervention
ranked from the literature and from the two defects above, and the run that
tests it is the point of shipping it. See docs/ULTRASOUND_FIRST.md section 1.3.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import logging

import numpy as np

__all__ = [
    "speckle", "tgc_gain", "acoustic_shadow", "dynamic_range",
    "UltrasoundAugment", "install", "config_from_dict",
]


logger = logging.getLogger(__name__)


def _unit(img: np.ndarray) -> tuple[np.ndarray, bool]:
    a = np.asarray(img)
    if np.issubdtype(a.dtype, np.integer):
        return a.astype(np.float32) / 255.0, True
    return a.astype(np.float32), False


def _restore(a: np.ndarray, was_int: bool) -> np.ndarray:
    a = np.clip(a, 0.0, 1.0)
    return (a * 255.0).round().astype(np.uint8) if was_int else a


def speckle(img: np.ndarray, *, strength: float = 0.3, rng=None) -> np.ndarray:
    """Multiplicative Rayleigh-like speckle: a different scatterer realisation.

    Speckle is not additive sensor noise -- it is the interference pattern of
    sub-resolution scatterers, so it scales with the underlying echo. A
    multiplicative Gamma field with unit mean reproduces that behaviour: bright
    tissue gets a noisy texture, anechoic lumen stays dark. Additive Gaussian
    noise would fill the vessel lumen with grain, which is the one place a
    vascular policy must see as empty.
    """
    rng = np.random.default_rng() if rng is None else rng
    a, was_int = _unit(img)
    assert 0.0 <= strength <= 1.0, "strength is a fraction"
    if strength == 0.0:
        return _restore(a, was_int)
    # Gamma(k, 1/k) has mean 1 and variance 1/k; k from strength.
    k = max(1.0 / (strength ** 2 + 1e-6), 1.0)
    field = rng.gamma(k, 1.0 / k, a.shape[:2]).astype(np.float32)
    if a.ndim == 3:
        field = field[..., None]
    return _restore(a * field, was_int)


def tgc_gain(img: np.ndarray, *, max_slope: float = 0.4, rng=None) -> np.ndarray:
    """Depth-dependent gain -- the TGC sliders a sonographer actually moves.

    A linear gain ramp down the image (row 0 = transducer face). Positive slope
    brightens the far field, negative brightens the near field, which is exactly
    the knob that differs between the three imaging domains in this dataset.
    """
    rng = np.random.default_rng() if rng is None else rng
    a, was_int = _unit(img)
    slope = float(rng.uniform(-max_slope, max_slope))
    depth = np.linspace(0.0, 1.0, a.shape[0], dtype=np.float32)
    ramp = (1.0 + slope * depth)[:, None]
    if a.ndim == 3:
        ramp = ramp[..., None]
    return _restore(a * ramp, was_int)


def acoustic_shadow(
    img: np.ndarray, *, width_frac: float = 0.12, depth_frac: float = 0.5,
    strength: float = 0.8, rng=None,
) -> np.ndarray:
    """A shadow wedge below a notional attenuator: bone, gas, or lost coupling.

    Shadows start at a depth and widen with it, and they attenuate rather than
    blacken -- a hard black bar is not what a shadow looks like and teaches the
    model an edge that does not exist.
    """
    rng = np.random.default_rng() if rng is None else rng
    a, was_int = _unit(img)
    h, w = a.shape[:2]
    start = int(h * float(rng.uniform(0.1, max(depth_frac, 0.11))))
    centre = int(w * float(rng.uniform(0.15, 0.85)))
    half = max(int(w * width_frac / 2), 1)

    atten = np.ones((h, w), dtype=np.float32)
    for r in range(start, h):
        spread = 1.0 + 1.5 * (r - start) / max(h - start, 1)     # widens with depth
        lo = max(int(centre - half * spread), 0)
        hi = min(int(centre + half * spread), w)
        depth_in = (r - start) / max(h - start, 1)
        atten[r, lo:hi] = 1.0 - strength * min(depth_in * 2.0, 1.0)
    if a.ndim == 3:
        atten = atten[..., None]
    return _restore(a * atten, was_int)


def dynamic_range(img: np.ndarray, *, gamma_range=(0.7, 1.4), rng=None) -> np.ndarray:
    """Log-compression / dynamic-range preset differences, as a gamma curve."""
    rng = np.random.default_rng() if rng is None else rng
    a, was_int = _unit(img)
    g = float(rng.uniform(*gamma_range))
    return _restore(np.power(np.clip(a, 0.0, 1.0), g), was_int)


@dataclass(frozen=True)
class UltrasoundAugment:
    """Probabilities for each augmentation. All independent, all per-frame."""

    speckle: float = 0.35
    tgc: float = 0.30
    shadow: float = 0.20
    dynamic_range: float = 0.30
    speckle_strength: float = 0.3
    tgc_max_slope: float = 0.4
    shadow_strength: float = 0.8

    def __post_init__(self) -> None:
        for name in ("speckle", "tgc", "shadow", "dynamic_range"):
            p = getattr(self, name)
            assert 0.0 <= p <= 1.0, f"{name} probability {p} outside [0,1]"

    def apply(self, image: np.ndarray, *, rng=None) -> np.ndarray:
        """Apply the sampled subset, in acoustically sensible order."""
        rng = np.random.default_rng() if rng is None else rng
        out = image
        # Shadow first (it is a propagation effect), then gain, then the
        # scatterer realisation, then the display curve -- the order the signal
        # actually passes through on a real machine.
        if rng.random() < self.shadow:
            out = acoustic_shadow(out, strength=self.shadow_strength, rng=rng)
        if rng.random() < self.tgc:
            out = tgc_gain(out, max_slope=self.tgc_max_slope, rng=rng)
        if rng.random() < self.speckle:
            out = speckle(out, strength=self.speckle_strength, rng=rng)
        if rng.random() < self.dynamic_range:
            out = dynamic_range(out, rng=rng)
        return out

    def to_dict(self) -> dict[str, Any]:
        return {"speckle": self.speckle, "tgc": self.tgc, "shadow": self.shadow,
                "dynamic_range": self.dynamic_range,
                "speckle_strength": self.speckle_strength,
                "tgc_max_slope": self.tgc_max_slope,
                "shadow_strength": self.shadow_strength}


def config_from_dict(cfg: dict[str, Any] | None) -> UltrasoundAugment | None:
    """Build from a train.yaml `us_augmentation:` block. None when disabled."""
    if not cfg or not cfg.get("enabled"):
        return None
    known = {f: cfg[f] for f in UltrasoundAugment.__dataclass_fields__ if f in cfg}
    unknown = set(cfg) - set(known) - {"enabled"}
    assert not unknown, (
        f"unknown us_augmentation keys {sorted(unknown)} -- a typo here would "
        f"silently train without the augmentation it claims to use"
    )
    return UltrasoundAugment(**known)


def install(aug: UltrasoundAugment | None) -> dict[str, Any]:
    """Append the augmentations to GR00T-H's albumentations train transform.

    **Why a patch and not a config key.** GR00T-H's `extra_augmentation_config`
    reads exactly two keys -- `background_noise_transforms` and
    `masked_region_transforms` -- and both need a per-frame segmentation mask
    this dataset does not have; every other key is silently dropped
    (`image_augmentations.py:451,462`). There is no supported way to add a
    transform. So this patches the ONE symbol that builds the pipeline:
    `processing_gr00t_n1d7.build_image_transformations_albumentations`, which is
    where the processor resolves it (that module imports the name directly, so
    patching `image_augmentations` instead would have no effect -- a mistake
    that would fail silently and train without the augmentation).

    Call before `gr00t.experiment.experiment.run`. Returns a record for
    `runconfig.json`; a no-op record when `aug` is None.
    """
    if aug is None:
        return {"installed": False}

    import albumentations as A
    from gr00t.model.gr00t_n1d7 import processing_gr00t_n1d7 as P

    class _USTransform(A.ImageOnlyTransform):
        def __init__(self, spec: UltrasoundAugment, p: float = 1.0):
            super().__init__(p=p)
            self.spec = spec

        def apply(self, img, **params):           # noqa: D102
            return self.spec.apply(img)

        def get_transform_init_args_names(self):  # keeps ReplayCompose happy
            return ()

    original = P.build_image_transformations_albumentations
    if getattr(original, "_sonata_us_patched", False):
        return {"installed": True, "already": True, "config": aug.to_dict()}

    def patched(*args: Any, **kwargs: Any):
        train_t, eval_t = original(*args, **kwargs)
        # Train only. The eval transform stays deterministic, or every reported
        # number would carry augmentation noise.
        train_t.transforms = list(train_t.transforms) + [_USTransform(aug)]
        return train_t, eval_t

    patched._sonata_us_patched = True             # type: ignore[attr-defined]
    P.build_image_transformations_albumentations = patched
    return {"installed": True, "config": aug.to_dict(),
            "patched": "processing_gr00t_n1d7.build_image_transformations_albumentations"}


# --------------------------------------------------------------------------
# Transform audit
# --------------------------------------------------------------------------

def describe_transforms(pipeline: Any) -> list[dict[str, Any]]:
    """Flatten an albumentations pipeline into a readable, comparable list.

    Nested Composes are walked, so a transform buried one level down is still
    counted. Each entry carries the name and the probability, because `p=1.0`
    is the difference between "sometimes" and "every sample" and it is exactly
    the detail that went unnoticed with A.Rotate.
    """
    out: list[dict[str, Any]] = []

    def walk(node: Any, depth: int = 0) -> None:
        for t in getattr(node, "transforms", []) or []:
            entry = {"name": type(t).__name__, "depth": depth,
                     "p": float(getattr(t, "p", float("nan")))}
            limit = getattr(t, "limit", None)
            if limit is not None:
                entry["limit"] = limit
            out.append(entry)
            if getattr(t, "transforms", None):
                walk(t, depth + 1)

    walk(pipeline)
    return out


AUDIT_PARAM_KEYS = ("image_target_size", "image_crop_size",
                    "random_rotation_angle", "color_jitter_params",
                    "shortest_image_edge", "crop_fraction")
"""The six positional arguments of `build_image_transformations_albumentations`.

They have to be supplied, not defaulted: the function has no defaults, and
guessing them would audit a pipeline nobody trains with. `train.build_train_config`
resolves all six, so the launch path passes exactly what it emitted.
"""


def audit_transforms(params: dict[str, Any],
                     expected_count: int | None = None,
                     forbid: Sequence[str] = ("Rotate", "RandomRotate90",
                                              "SafeRotate", "Affine")) -> dict[str, Any]:
    """Resolve GR00T-H's train transform, log it, and assert what it contains.

    **Why an assertion and not a comment.** Two Table S2 augmentations were
    silently absent from every run for weeks -- `extra_augmentation_config`
    accepts exactly two keys and drops the rest without raising -- and the runs
    reported full recipe compliance the whole time. A config that claims an
    augmentation and a pipeline that does not apply it cannot be told apart by
    reading either one. This resolves the pipeline that will actually run and
    compares it against what was asked for.

    `forbid` defaults to the geometric transforms that move the image without
    moving the action label. On probe-mounted imaging that teaches the wrong
    invariance: the label says "sweep along +x" while the image says the probe
    is tilted five degrees, and the policy is asked to be invariant to exactly
    the thing it is supposed to predict. `A.Rotate(limit=5, p=1.0)` applied it
    to *every* sample.

    Returns the resolved list. Raises AssertionError on a forbidden transform
    or a count mismatch -- at launch, not after a night of training.
    """
    from gr00t.model.gr00t_n1d7 import processing_gr00t_n1d7 as P

    missing = [k for k in AUDIT_PARAM_KEYS if k not in params]
    assert not missing, (
        f"transform audit needs the resolved augmentation parameters; missing "
        f"{missing}. They come from train.build_train_config -- auditing with "
        f"guessed values would describe a pipeline this run does not build."
    )
    train_t, eval_t = P.build_image_transformations_albumentations(
        *(params[k] for k in AUDIT_PARAM_KEYS),
        extra_augmentation_config=params.get("extra_augmentation_config"),
    )
    resolved = describe_transforms(train_t)
    names = [e["name"] for e in resolved]

    logger.info("resolved TRAIN image transforms (%d):", len(resolved))
    for e in resolved:
        extra = f" limit={e['limit']}" if "limit" in e else ""
        logger.info("  %s%s p=%.2f%s", "  " * e["depth"], e["name"], e["p"], extra)
    logger.info("resolved EVAL image transforms (%d): %s",
                len(describe_transforms(eval_t)),
                [e["name"] for e in describe_transforms(eval_t)])

    offenders = sorted(set(names) & set(forbid))
    assert not offenders, (
        f"forbidden geometric transform(s) in the train pipeline: {offenders}. "
        f"These rotate or warp the image without rotating the action label, "
        f"which on probe-mounted ultrasound trains the policy to ignore the "
        f"very geometry it predicts. Set `random_rotation_angle: 0` in "
        f"train.yaml, or rotate the label with the image and pass "
        f"forbid=() deliberately."
    )
    if expected_count is not None:
        assert len(resolved) == int(expected_count), (
            f"expected {expected_count} train transforms, resolved {len(resolved)}: "
            f"{names}. Either the recipe changed or a config key was silently "
            f"dropped -- GR00T-H ignores unknown augmentation keys without "
            f"raising, which is how two Table S2 augmentations went missing."
        )
    return {"train": resolved, "n_train": len(resolved),
            "eval": describe_transforms(eval_t),
            "params": {k: params[k] for k in AUDIT_PARAM_KEYS}}
