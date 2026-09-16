"""Ultrasound-physics augmentation: the properties that make it ultrasound."""

from __future__ import annotations

import numpy as np
import pytest

from sonata_groot.us_augment import (UltrasoundAugment, acoustic_shadow,
                                     config_from_dict, dynamic_range, install,
                                     speckle, tgc_gain)


def _frame(rng, shape=(96, 96)):
    return (np.clip(rng.gamma(2.0, 0.12, shape), 0, 1) * 255).astype(np.uint8)


def test_speckle_is_multiplicative_so_anechoic_stays_anechoic():
    """The vessel lumen must stay black.

    Additive noise fills it with grain, which is the one thing a vascular
    policy must be able to see as empty. Multiplicative speckle cannot.
    """
    rng = np.random.default_rng(0)
    img = _frame(rng)
    img[40:60, 40:60] = 0                       # the lumen
    out = speckle(img, strength=0.5, rng=rng)
    assert out[40:60, 40:60].max() == 0


def test_speckle_preserves_mean_intensity_within_noise():
    rng = np.random.default_rng(1)
    img = _frame(rng)
    out = speckle(img, strength=0.3, rng=rng)
    assert out.mean() == pytest.approx(img.mean(), rel=0.1)


def test_tgc_gain_is_monotone_in_depth():
    rng = np.random.default_rng(2)
    flat = np.full((64, 64), 120, dtype=np.uint8)
    out = tgc_gain(flat, max_slope=0.4, rng=rng).astype(float)
    near, far = out[:8].mean(), out[-8:].mean()
    assert near != pytest.approx(far, abs=1.0), "a TGC ramp must change with depth"


def test_shadow_attenuates_below_its_start_and_never_above():
    rng = np.random.default_rng(3)
    flat = np.full((64, 64), 200, dtype=np.uint8)
    out = acoustic_shadow(flat, strength=0.8, rng=rng)
    assert out[:6].min() == 200, "nothing above the attenuator may darken"
    assert out.min() < 200, "a shadow must actually attenuate"


def test_shadow_is_graded_not_a_black_bar():
    rng = np.random.default_rng(4)
    out = acoustic_shadow(np.full((64, 64), 200, np.uint8), strength=0.8, rng=rng)
    darkened = out[out < 200]
    assert len(np.unique(darkened)) > 1, "a hard-edged bar teaches a fake edge"


def test_dynamic_range_preserves_black_and_white():
    rng = np.random.default_rng(5)
    img = np.array([[0, 255]], dtype=np.uint8)
    out = dynamic_range(img, rng=rng)
    assert out[0, 0] == 0 and out[0, 1] == 255


def test_dtype_and_shape_round_trip_for_three_channel_frames():
    rng = np.random.default_rng(6)
    img = np.repeat(_frame(rng)[:, :, None], 3, axis=2)
    out = UltrasoundAugment().apply(img, rng=rng)
    assert out.shape == img.shape and out.dtype == np.uint8


def test_float_frames_stay_float_and_in_range():
    rng = np.random.default_rng(7)
    img = np.clip(rng.gamma(2.0, 0.12, (32, 32)), 0, 1).astype(np.float32)
    out = UltrasoundAugment().apply(img, rng=rng)
    assert out.dtype == np.float32 and 0.0 <= out.min() and out.max() <= 1.0


def test_is_deterministic_under_a_seeded_generator():
    img = _frame(np.random.default_rng(8))
    a = UltrasoundAugment().apply(img, rng=np.random.default_rng(99))
    b = UltrasoundAugment().apply(img, rng=np.random.default_rng(99))
    assert np.array_equal(a, b), "an unseedable augmentation makes A/Bs unreadable"


# --------------------------------------------------------------------------
# config and install
# --------------------------------------------------------------------------

def test_disabled_config_is_none_and_install_is_a_noop():
    assert config_from_dict(None) is None
    assert config_from_dict({"enabled": False}) is None
    assert install(None) == {"installed": False}


def test_typo_in_the_config_block_is_refused():
    """Silently ignoring `speckel:` would train without the augmentation."""
    with pytest.raises(AssertionError, match="unknown us_augmentation keys"):
        config_from_dict({"enabled": True, "speckel": 0.5})


def test_probabilities_are_validated():
    with pytest.raises(AssertionError, match="outside"):
        UltrasoundAugment(speckle=1.5)


def test_install_patches_the_symbol_the_processor_actually_resolves(monkeypatch):
    """processing_gr00t_n1d7 imports the builder by name.

    Patching `image_augmentations` instead would leave the processor using the
    original -- training would report the augmentation and not apply it.
    """
    pytest.importorskip("albumentations")
    P = pytest.importorskip("gr00t.model.gr00t_n1d7.processing_gr00t_n1d7")

    calls = {"n": 0}

    class _FakeCompose:
        def __init__(self):
            self.transforms = ["existing"]

    def fake_builder(*a, **kw):
        calls["n"] += 1
        return _FakeCompose(), _FakeCompose()

    monkeypatch.setattr(P, "build_image_transformations_albumentations", fake_builder)
    rec = install(UltrasoundAugment())
    assert rec["installed"]

    train_t, eval_t = P.build_image_transformations_albumentations(1, 2, 3, None, 4, 5)
    assert calls["n"] == 1
    assert len(train_t.transforms) == 2, "our transform must be appended to train"
    assert len(eval_t.transforms) == 1, "eval must stay deterministic"


# --------------------------------------------------------------------------
# Transform audit
# --------------------------------------------------------------------------

def _params(rotation: int = 0) -> dict:
    return {"image_target_size": [224, 392], "image_crop_size": [224, 392],
            "random_rotation_angle": rotation, "shortest_image_edge": 256,
            "crop_fraction": 0.95,
            "color_jitter_params": {"brightness": 0.12, "contrast": 0.15,
                                    "saturation": 0.15, "hue": 0.02}}


def test_describe_transforms_walks_nested_composes():
    A = pytest.importorskip("albumentations")
    from sonata_groot import us_augment as U

    pipeline = A.Compose([A.Rotate(limit=5, p=1.0),
                          A.Compose([A.HorizontalFlip(p=0.5)])])
    got = U.describe_transforms(pipeline)
    names = [e["name"] for e in got]
    assert "Rotate" in names and "HorizontalFlip" in names
    rot = next(e for e in got if e["name"] == "Rotate")
    assert rot["p"] == 1.0, "p=1.0 is the detail that went unnoticed"
    assert rot["limit"] == (-5, 5)


@pytest.mark.needs_gpu
def test_audit_catches_a_rotation_that_does_not_move_the_label():
    pytest.importorskip("gr00t")
    from sonata_groot import us_augment as U

    with pytest.raises(AssertionError, match="forbidden geometric transform"):
        U.audit_transforms(_params(rotation=5))


@pytest.mark.needs_gpu
def test_audit_passes_and_counts_with_rotation_off():
    pytest.importorskip("gr00t")
    from sonata_groot import us_augment as U

    record = U.audit_transforms(_params(rotation=0), expected_count=9)
    assert record["n_train"] == 9
    assert "Rotate" not in [e["name"] for e in record["train"]]


@pytest.mark.needs_gpu
def test_audit_fails_on_an_unexpected_count():
    """A silently dropped augmentation key must stop the run, not the reader."""
    pytest.importorskip("gr00t")
    from sonata_groot import us_augment as U

    with pytest.raises(AssertionError, match="expected 99 train transforms"):
        U.audit_transforms(_params(rotation=0), expected_count=99)


def test_audit_refuses_to_guess_missing_parameters():
    from sonata_groot import us_augment as U

    with pytest.raises(AssertionError, match="missing"):
        U.audit_transforms({"image_target_size": [224, 392]})
