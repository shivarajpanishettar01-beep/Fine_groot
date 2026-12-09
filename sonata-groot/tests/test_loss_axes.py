"""Per-axis loss decomposition.

Pure logic, no torch. `group_means` and `weighted_total` are written against
the small set of operations numpy and torch share, so exercising them with
numpy here exercises the same code that runs on the GPU.

The load-bearing test is `test_neutral_weights_return_the_original_object`:
the whole premise of shipping this on by default is that it cannot move a
training curve.
"""

from __future__ import annotations

import numpy as np
import pytest

from sonata_groot import actions as A
from sonata_groot import loss_axes as L


def _batch(n_dims: int = 32, horizon: int = 4, batch: int = 2, *, action_dim: int = 9,
           real_steps: int = 3, seed: int = 0):
    """An (action_loss, action_mask) pair shaped like GR00T-H's.

    The mask mirrors `processing_gr00t_n1d7.py:552-554`: padded steps and padded
    dimensions are zeroed, and `action_loss` arrives already multiplied by it.
    """
    rng = np.random.default_rng(seed)
    mask = np.zeros((batch, horizon, n_dims))
    mask[:, :real_steps, :action_dim] = 1.0
    loss = rng.random((batch, horizon, n_dims)) * mask
    return loss, mask


def test_groups_partition_every_dimension_exactly_once():
    groups = L.axis_groups(32)
    flat = [d for dims in groups.values() for d in dims]
    assert sorted(flat) == list(range(32))
    assert len(flat) == len(set(flat))


def test_groups_match_the_rel_xyz_rot6d_layout():
    groups = L.axis_groups(A.RELATIVE_DIM)
    assert groups["in_plane"] == [0, 1]
    assert groups["contact"] == [2]
    assert groups["rotation"] == list(range(3, 9))
    assert groups["other"] == []


def test_contact_axis_is_configurable():
    groups = L.axis_groups(A.RELATIVE_DIM, contact_axis=0)
    assert groups["contact"] == [0]
    assert groups["in_plane"] == [1, 2]


def test_rejects_an_action_dim_too_small_to_hold_the_layout():
    with pytest.raises(AssertionError, match="smaller than"):
        L.axis_groups(A.RELATIVE_DIM - 1)


def test_rejects_a_rotation_dimension_as_the_contact_axis():
    with pytest.raises(AssertionError, match="not a translation dimension"):
        L.axis_groups(A.RELATIVE_DIM, contact_axis=4)


def test_group_means_are_per_element_not_per_group_share():
    loss, mask = _batch()
    groups = L.axis_groups(loss.shape[-1])
    means = L.group_means(loss, mask, groups)

    for name in L.GROUP_NAMES:
        dims = groups[name]
        expected = loss[..., dims].sum() / (mask[..., dims].sum() + L.EPS)
        assert means[name] == pytest.approx(expected)

    # Directly comparable across groups of different width: a uniform loss
    # gives all three the same mean, which a share-of-total would not.
    flat = mask.copy()
    means_flat = L.group_means(flat, mask, groups)
    assert means_flat["in_plane"] == pytest.approx(means_flat["contact"])
    assert means_flat["contact"] == pytest.approx(means_flat["rotation"])


def test_empty_groups_are_skipped_rather_than_divided_by_zero():
    loss, mask = _batch(n_dims=A.RELATIVE_DIM)
    groups = L.axis_groups(A.RELATIVE_DIM)
    means = L.group_means(loss, mask, groups)
    assert "other" not in means
    assert set(means) == set(L.GROUP_NAMES)


def test_neutral_weights_return_the_original_object():
    """The no-op guarantee: not recomputed, not re-summed, the same tensor."""
    loss, mask = _batch()
    groups = L.axis_groups(loss.shape[-1])
    original = loss.sum() / (mask.sum() + L.EPS)
    weights = {"in_plane": 1.0, "contact": 1.0, "rotation": 1.0, "other": 1.0}
    assert L.weighted_total(loss, mask, groups, weights, original) is original


def test_recomposition_telescopes_back_to_the_original_loss():
    """Forced recomputation (original=None) still agrees with GR00T-H's scalar."""
    loss, mask = _batch()
    groups = L.axis_groups(loss.shape[-1])
    original = loss.sum() / (mask.sum() + L.EPS)
    weights = {"in_plane": 1.0, "contact": 1.0, "rotation": 1.0, "other": 1.0}
    got = L.weighted_total(loss, mask, groups, weights, None)
    assert got == pytest.approx(original, rel=1e-12, abs=1e-15)


def test_a_weight_scales_only_its_own_group_against_the_global_denominator():
    loss, mask = _batch()
    groups = L.axis_groups(loss.shape[-1])
    denom = mask.sum() + L.EPS
    original = loss.sum() / denom
    weights = {"in_plane": 1.0, "contact": 3.0, "rotation": 1.0, "other": 1.0}

    got = L.weighted_total(loss, mask, groups, weights, original)
    expected = original + 2.0 * loss[..., groups["contact"]].sum() / denom
    assert got == pytest.approx(expected)


def test_zeroing_a_weight_removes_exactly_that_group():
    loss, mask = _batch()
    groups = L.axis_groups(loss.shape[-1])
    denom = mask.sum() + L.EPS
    weights = {"in_plane": 1.0, "contact": 0.0, "rotation": 1.0, "other": 1.0}
    got = L.weighted_total(loss, mask, groups, weights, loss.sum() / denom)
    kept = groups["in_plane"] + groups["rotation"] + groups["other"]
    assert got == pytest.approx(loss[..., kept].sum() / denom)


def test_padded_dimensions_and_steps_contribute_nothing():
    """Masked columns are carried through `other` and must stay inert."""
    loss, mask = _batch()
    groups = L.axis_groups(loss.shape[-1])
    weights = {"in_plane": 1.0, "contact": 1.0, "rotation": 1.0, "other": 1.0}
    base = L.weighted_total(loss, mask, groups, weights, None)

    noisy = loss.copy()
    noisy[:, :, A.RELATIVE_DIM:] += 1e3          # padded dims
    noisy[:, 3:, :] += 1e3                       # padded steps
    noisy = noisy * mask                         # ...as GR00T-H masks them
    assert L.weighted_total(noisy, mask, groups, weights, None) == pytest.approx(base)


def test_is_neutral_is_exact_not_approximate():
    assert L.is_neutral({"a": 1.0, "b": 1.0})
    assert not L.is_neutral({"a": 1.0, "b": 0.999999})


def test_config_disabled_or_absent_is_none():
    assert L.config_from_dict(None) is None
    assert L.config_from_dict({}) is None
    assert L.config_from_dict({"enabled": False, "contact": 5.0}) is None


def test_config_defaults_are_neutral():
    cfg = L.config_from_dict({"enabled": True})
    assert cfg is not None and cfg.neutral
    assert cfg.weights == {"in_plane": 1.0, "contact": 1.0, "rotation": 1.0,
                           "other": 1.0}


def test_config_with_a_weight_is_not_neutral():
    cfg = L.config_from_dict({"enabled": True, "contact": 0.5})
    assert cfg is not None and not cfg.neutral
    assert cfg.to_dict()["contact"] == 0.5


def test_padding_group_is_never_weighted():
    cfg = L.config_from_dict({"enabled": True, "contact": 4.0})
    assert cfg is not None
    assert cfg.weights["other"] == 1.0


def test_config_rejects_a_typo():
    with pytest.raises(AssertionError, match="unknown loss_axes keys"):
        L.config_from_dict({"enabled": True, "in_plane_weight": 2.0})


def test_config_rejects_a_negative_weight():
    with pytest.raises(AssertionError, match="finite and non-negative"):
        L.config_from_dict({"enabled": True, "rotation": -1.0})


def test_install_of_none_is_a_recorded_no_op():
    assert L.install(None) == {"installed": False}


def test_the_shipped_default_config_is_neutral():
    """configs/train.yaml turns this on. It must not change the objective."""
    yaml = pytest.importorskip("yaml")
    from pathlib import Path

    cfg = yaml.safe_load(
        (Path(__file__).resolve().parents[1] / "configs" / "train.yaml").read_text()
    )
    block = cfg.get("loss_axes")
    assert block and block.get("enabled") is True, "loss_axes should ship enabled"
    parsed = L.config_from_dict(block)
    assert parsed is not None and parsed.neutral, (
        "the default train.yaml must report the decomposition without "
        "reweighting the loss"
    )
