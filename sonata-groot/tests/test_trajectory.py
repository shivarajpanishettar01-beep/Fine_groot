"""3D trajectory mapping and its per-axis decomposition.

Pure logic on synthetic chunks -- no evaluation run required. The one test
worth reading twice is `test_translation_is_added_in_base_frame_not_rotated`:
that convention is GR00T-H's, getting it wrong still draws a plausible picture,
and a picture is not a check.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from sonata_groot import actions as A
from sonata_groot import trajectory as T


def _chunk(dxyz: np.ndarray) -> np.ndarray:
    """(H,9) relative chunk with the given translations and identity rotation."""
    h = len(dxyz)
    out = np.zeros((h, A.RELATIVE_DIM))
    out[:, 0:3] = dxyz
    out[:, 3:9] = A.ROT6D_IDENTITY
    return out


def test_compose_places_the_path_at_the_reference_in_millimetres():
    ref = np.array([[0.1, 0.2, 0.3, 0.0, 0.0, 0.0]])
    rel = _chunk(np.array([[0.001, 0.0, 0.0], [0.002, 0.0, 0.0]]))[None]
    out = T.compose_paths(rel, ref)
    assert out.shape == (1, 2, 3)
    assert out[0, 0] == pytest.approx([101.0, 200.0, 300.0])
    assert out[0, 1] == pytest.approx([102.0, 200.0, 300.0])


def test_translation_is_added_in_base_frame_not_rotated():
    """GR00T-H's convention: the action is a base-frame displacement.

    With a reference yawed 90 degrees, a tool-frame reading would send a +x
    action into +y. It must not.
    """
    ref = np.array([[0.0, 0.0, 0.0, 0.0, 0.0, np.pi / 2]])
    rel = _chunk(np.array([[0.010, 0.0, 0.0]]))[None]
    out = T.compose_paths(rel, ref)
    assert out[0, 0] == pytest.approx([10.0, 0.0, 0.0], abs=1e-9)


def test_compose_rejects_a_reference_that_does_not_match_the_chunks():
    rel = _chunk(np.zeros((3, 3)))[None]
    with pytest.raises(AssertionError, match="reference poses"):
        T.compose_paths(rel, np.zeros((2, A.POSE_DIM)))


def test_path_length_is_arc_length_not_displacement():
    """Out and back travels twice the distance and displaces nothing."""
    out_and_back = np.array([[[0, 0, 0], [4, 0, 0], [0, 0, 0]]], dtype=float)
    lens = T.path_lengths(out_and_back)
    assert lens["in_plane_mm"][0] == pytest.approx(8.0)
    assert lens["contact_mm"][0] == pytest.approx(0.0)
    errs = T.endpoint_errors(out_and_back, out_and_back)
    assert errs["total_mm"][0] == pytest.approx(0.0)


def test_path_length_separates_the_two_axes():
    path = np.array([[[0, 0, 0], [3, 4, 0], [3, 4, 2]]], dtype=float)
    lens = T.path_lengths(path)
    assert lens["in_plane_mm"][0] == pytest.approx(5.0)
    assert lens["contact_mm"][0] == pytest.approx(2.0)
    assert lens["total_mm"][0] == pytest.approx(7.0)


def test_endpoint_components_are_pythagorean():
    rng = np.random.default_rng(0)
    truth = rng.normal(size=(20, 5, 3))
    pred = truth + rng.normal(scale=0.4, size=truth.shape)
    e = T.endpoint_errors(truth, pred)
    assert e["in_plane_mm"] ** 2 + e["contact_mm"] ** 2 == pytest.approx(
        e["total_mm"] ** 2
    )


def test_signed_contact_error_keeps_press_in_apart_from_lift_off():
    truth = np.zeros((2, 2, 3))
    pred = np.zeros((2, 2, 3))
    pred[0, -1, 2] = +3.0          # above the surface: lifted off
    pred[1, -1, 2] = -3.0          # below: pressed in
    e = T.endpoint_errors(truth, pred)
    assert e["contact_mm"] == pytest.approx([3.0, 3.0])
    assert e["contact_signed_mm"] == pytest.approx([3.0, -3.0])


def _map(n: int = 8) -> T.TrajectoryMap:
    rng = np.random.default_rng(1)
    truth = rng.normal(size=(n, 6, 3))
    pred = truth + rng.normal(scale=0.2, size=truth.shape)
    phase = np.array((["approach", "sweeping"] * n)[:n], dtype="U16")
    return T.TrajectoryMap(
        episode_index=7, method="m", truth_mm=truth, pred_mm=pred,
        reference_mm=truth[:, 0, :], phase=phase,
        force_n=np.linspace(0.0, 8.0, n),
    )


def test_summary_reports_every_phase_present_and_no_others():
    s = _map().summary()
    assert s["episode_index"] == 7 and s["n_chunks"] == 8
    assert set(s["per_phase"]) == {"approach", "sweeping"}
    assert sum(v["n_chunks"] for v in s["per_phase"].values()) == 8


def test_summary_is_json_serialisable():
    json.dumps(_map().summary())          # raises on a stray numpy scalar


def test_save_writes_the_curves_and_the_scalars(tmp_path):
    tm = _map()
    paths = tm.save(tmp_path)
    assert paths["arrays"].exists() and paths["summary"].exists()
    with np.load(paths["arrays"]) as z:
        assert z["truth_mm"].shape == tm.truth_mm.shape
        assert list(z["phase"]) == list(tm.phase)
    assert json.loads(paths["summary"].read_text())["n_chunks"] == 8


def test_phases_match_the_metrics_module():
    """A reordering in metrics.py must break here, not relabel a figure."""
    from sonata_groot import metrics as M

    assert T.PHASES == M.PHASES
