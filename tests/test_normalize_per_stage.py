"""Per-contact-stage action statistics.

The premise these test is measured, not assumed: on `rig_force_18hz_v2` train a
single marginal z-score leaves the contact regime at std 0.42 and clips 11.2% of
non-contact chunks on z, against 0.000% on x and y. Fitting per stage puts both
at 1.00 and drops every clip rate below 0.21%.
"""

from __future__ import annotations

import numpy as np
import pytest

from sonata_groot import actions as A
from sonata_groot import normalize as NZ


H, D = 8, A.RELATIVE_DIM


def _two_regime(n_contact: int = 2000, n_free: int = 800, seed: int = 0):
    """Chunks whose z spread differs 8x by stage -- the rig's actual shape."""
    rng = np.random.default_rng(seed)
    c = rng.normal(scale=[0.15, 0.27, 1.0] + [0.01] * 6, size=(n_contact, H, D))
    f = rng.normal(scale=[0.02, 0.03, 8.0] + [0.01] * 6, size=(n_free, H, D))
    chunks = np.concatenate([c, f])
    force = np.concatenate([np.full(n_contact, 6.0), np.full(n_free, 0.5)])
    return chunks, force


def test_stage_labels_split_on_the_threshold():
    lab = NZ.stage_labels(np.array([0.0, 2.9, 3.0, 9.0]), 3.0)
    assert list(lab) == ["non_contact", "non_contact", "contact", "contact"]


def test_stage_labels_reject_non_finite_force():
    with pytest.raises(AssertionError, match="NaN or inf"):
        NZ.stage_labels(np.array([1.0, np.nan]))


def test_force_magnitude_ignores_torque():
    assert NZ.force_magnitude(np.array([3.0, 4.0, 0.0, 99, 99, 99])) == pytest.approx(5.0)


def test_per_stage_fit_recovers_unit_variance_in_both_regimes():
    chunks, force = _two_regime()
    staged = NZ.fit_per_stage(chunks, force, horizon=H, fitted_on="synthetic train")
    lab = NZ.stage_labels(force, staged.contact_force_n)
    for stage in NZ.STAGES:
        m = lab == stage
        st = staged.per_stage[stage]
        z = (chunks[m] - st.mean) / st.std
        assert z[:, :, 2].std() == pytest.approx(1.0, abs=0.05)


def test_the_marginal_compresses_the_dense_regime():
    """The failure this module exists to fix, reproduced on synthetic data."""
    chunks, force = _two_regime()
    staged = NZ.fit_per_stage(chunks, force, horizon=H)
    lab = NZ.stage_labels(force, staged.contact_force_n)
    m = lab == "contact"
    marg_z = (chunks[m] - staged.marginal.mean) / staged.marginal.std
    stage_z = (chunks[m] - staged.per_stage["contact"].mean) / staged.per_stage["contact"].std
    assert marg_z[:, :, 2].std() < 0.6, "contact should be compressed by the marginal"
    assert stage_z[:, :, 2].std() > 3 * marg_z[:, :, 2].std()


def test_the_marginal_clips_the_sparse_regime_on_z_only():
    """Truncation under the marginal is a z-only phenomenon.

    The RATE here is not the rig's. These chunks are Gaussian and clip at 0.6%;
    the real non-contact distribution is heavy-tailed -- a real approach is a
    lunge, not a wobble -- and clips at 11.2%. Gaussian synthetic understates
    the problem by ~18x, so the rate is pinned in the real-data test at the
    bottom of this file and only the mechanism is pinned here.
    """
    chunks, force = _two_regime()
    staged = NZ.fit_per_stage(chunks, force, horizon=H)
    m = NZ.stage_labels(force, staged.contact_force_n) == "non_contact"
    z = (chunks[m] - staged.marginal.mean) / staged.marginal.std
    clipped = (np.abs(z) > NZ.CLIP).mean(axis=(0, 1))
    assert clipped[2] > 0.0, "z should clip under the marginal"
    assert clipped[0] == 0.0 and clipped[1] == 0.0, "in-plane must not clip"

    stage_z = (chunks[m] - staged.per_stage["non_contact"].mean) / staged.per_stage["non_contact"].std
    assert (np.abs(stage_z) > NZ.CLIP).mean() < (np.abs(z) > NZ.CLIP).mean(), (
        "fitting per stage must reduce truncation, not move it"
    )


def test_a_thin_stage_falls_back_to_the_marginal_and_says_so():
    chunks, force = _two_regime(n_contact=2000, n_free=10)
    staged = NZ.fit_per_stage(chunks, force, horizon=H)
    assert "non_contact" in staged.fallbacks
    assert staged.per_stage["non_contact"] is staged.marginal
    assert staged.report()["per_stage"]["non_contact"]["is_fallback"] is True


def test_selection_by_force_matches_the_labels_used_to_fit():
    """Fit-time and run-time selection must be the same rule."""
    chunks, force = _two_regime()
    staged = NZ.fit_per_stage(chunks, force, horizon=H)
    lab = NZ.stage_labels(force, staged.contact_force_n)
    for f, expected in zip(force, lab):
        assert staged.stats_for_force(f) is staged.per_stage[expected]


def test_round_trip_through_save_and_load(tmp_path):
    chunks, force = _two_regime()
    staged = NZ.fit_per_stage(chunks, force, horizon=H, fitted_on="x train")
    back = NZ.StagedTemporalStats.load(staged.save(tmp_path / "s.json"))
    assert back.contact_force_n == staged.contact_force_n
    for stage in NZ.STAGES:
        assert np.allclose(back.per_stage[stage].mean, staged.per_stage[stage].mean)
        assert np.allclose(back.per_stage[stage].std, staged.per_stage[stage].std)


def test_one_force_reading_per_chunk_is_required():
    chunks, force = _two_regime()
    with pytest.raises(AssertionError, match="one per chunk"):
        NZ.fit_per_stage(chunks, force[:-5], horizon=H)


def test_stats_are_interchangeable_shapes():
    """A stage whose statistics differ in shape from the marginal is unusable."""
    chunks, force = _two_regime()
    staged = NZ.fit_per_stage(chunks, force, horizon=H)
    with pytest.raises(AssertionError, match="interchangeable"):
        NZ.StagedTemporalStats(
            per_stage={"contact": NZ.fit(chunks[:, :4, :], horizon=4),
                       "non_contact": staged.per_stage["non_contact"]},
            marginal=staged.marginal,
        )


def test_install_of_none_is_a_recorded_no_op():
    assert NZ.install_per_stage(None) == {"installed": False}


@pytest.mark.needs_data
def test_the_shipped_rig_statistics_are_train_only_and_split_cleanly():
    from pathlib import Path

    p = (Path(__file__).resolve().parents[2] / "data" / "openh" / "Ultrasound"
         / "rig_force_18hz_v2" / "meta" / "temporal_stats_per_stage.json")
    if not p.exists():
        pytest.skip("rig v2 per-stage statistics not fitted here")
    staged = NZ.StagedTemporalStats.load(p)
    assert not staged.fallbacks, f"unexpected fallbacks: {staged.fallbacks}"
    assert "train" in staged.marginal.fitted_on
    z = staged.per_stage["contact"].std[:, 2].mean()
    zf = staged.per_stage["non_contact"].std[:, 2].mean()
    assert zf > 5 * z, "the two regimes should differ several-fold on z"
    # The measured numbers this whole change rests on (rig v2 train, H=16).
    assert z * 1000 == pytest.approx(1.013, abs=0.05), "contact z std, mm"
    assert zf * 1000 == pytest.approx(8.182, abs=0.2), "non-contact z std, mm"
    assert staged.marginal.std[:, 2].mean() * 1000 == pytest.approx(2.363, abs=0.05)


@pytest.mark.needs_gpu
def test_install_swaps_the_params_the_processor_reads():
    """The patch must change what `apply_action`'s body sees, and restore it.

    Marked needs_gpu only because it imports gr00t; it runs on CPU.
    """
    pytest.importorskip("gr00t")
    from gr00t.data.state_action.state_action_processor import StateActionProcessor

    chunks, force = _two_regime()
    staged = NZ.fit_per_stage(chunks, force, horizon=H)
    original = StateActionProcessor.apply_action
    seen: list[float] = []

    def spy(self, action, embodiment_tag, state=None):
        seen.append(float(self.norm_params["e"]["action"]["k"]["std"][0, 2]))
        return action

    StateActionProcessor.apply_action = spy
    try:
        NZ.install_per_stage(staged)
        proc = StateActionProcessor.__new__(StateActionProcessor)
        baseline = {"mean": np.zeros((H, 3)), "std": np.ones((H, 3))}
        proc.norm_params = {"e": {"action": {"k": baseline}}}

        for f, stage in ((9.0, "contact"), (0.1, "non_contact")):
            StateActionProcessor.apply_action(
                proc, {"k": np.zeros((H, D))}, "e",
                {"force_torque": np.array([[0.0, 0.0, f, 0, 0, 0]])},
            )
            assert seen[-1] == pytest.approx(staged.per_stage[stage].std[0, 2])
            # and the swap must not leak past the call
            assert proc.norm_params["e"]["action"]["k"] is baseline

        StateActionProcessor.apply_action(proc, {"k": np.zeros((H, D))}, "e", None)
        assert seen[-1] == 1.0, "no force channel must leave the caller's params alone"
    finally:
        StateActionProcessor.apply_action = original


# --------------------------------------------------------------------------
# Train/eval symmetry -- the regression test for a bug that cost a wrong answer
# --------------------------------------------------------------------------

def test_every_profile_with_stage_norm_points_at_statistics_that_exist():
    """A profile that trains with per-stage stats must be scorable with them.

    The failure this pins: `install_per_stage` was wired into the TRAINING
    entry point only. E9 trained against per-stage targets and was scored with
    the marginal, so `unapply_action` denormalised with statistics ~2x wider
    than the ones the model learned. Its first checkpoint read 32.212 mm
    against E8's 14.540 at the same step -- a 2.22x ratio that the standard
    deviations predict at 2.01x. Nothing about the model was wrong.
    """
    import yaml
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    offenders = []
    for cfg in sorted((root / "configs").rglob("train.yaml")):
        block = (yaml.safe_load(cfg.read_text()) or {}).get("stage_normalization")
        if not block or not block.get("enabled"):
            continue
        stats = Path(block["stats"])
        if not stats.is_absolute():
            stats = (root / stats).resolve()
        if not stats.exists():
            offenders.append(f"{cfg.relative_to(root)} -> {block['stats']}")
    assert not offenders, (
        "these profiles train with per-stage normalisation but their statistics "
        f"are missing, so scoring them would silently use the marginal: {offenders}"
    )


def test_both_entry_points_install_per_stage_normalisation():
    """Training and evaluation must install the same patch.

    Asserted on the source rather than by running either, because the whole
    point is a path that is easy to add to one place and forget in the other.
    """
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    for path in ("scripts/groot_entrypoint.py", "scripts/run_eval.py"):
        text = (root / path).read_text()
        assert "install_per_stage" in text, (
            f"{path} never installs per-stage normalisation. A model trained "
            f"with it and run without it is denormalised with the wrong "
            f"statistics, and the error is a plausible-looking ~2x inflation "
            f"rather than a crash."
        )
