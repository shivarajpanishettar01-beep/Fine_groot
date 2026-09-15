"""Per-chunk audit: the view that catches what aggregate MAE hides."""

from __future__ import annotations

import numpy as np
import pytest

from sonata_groot import chunk_audit as CA


def _episode(tmp_path, ep, pred, target, phase=None, force=None, split="val",
             name="pred_ft_x"):
    d = tmp_path / "m" / split / "episodes" / f"episode_{ep:06d}"
    d.mkdir(parents=True)
    n, H = pred.shape[0], pred.shape[1]
    z = np.zeros((n, H, 9), dtype=np.float32)
    P = z.copy(); P[:, :, :3] = pred
    T = z.copy(); T[:, :, :3] = target
    np.savez(d / "arrays.npz", t=np.arange(n, dtype=np.int32),
             target=T, **{name: P},
             pred_zero_delta=z.copy(), pred_copy_last=z.copy(),
             pred_constant_velocity=z.copy(), pred_oracle=T.copy(),
             phase=np.array(phase if phase is not None else ["sweeping"] * n),
             force_n=np.asarray(force if force is not None else [4.0] * n,
                                dtype=np.float32),
             speed_mm_s=np.zeros(n, dtype=np.float32))
    return tmp_path


def test_blowup_is_detected_and_attributed_to_its_axis(tmp_path):
    n, H = 10, 4
    tgt = np.zeros((n, H, 3), np.float32)          # probe does not move
    pred = np.zeros((n, H, 3), np.float32)
    pred[3, :, 2] = 0.030                          # 30 mm on z, one chunk
    _episode(tmp_path, 0, pred, tgt)
    b = CA.blowups(tmp_path / "m", "val")
    v = b["per_episode"][0]
    assert v["n_blowups"] == 1
    assert v["dominant_axis"] == "z"
    assert b["rate"] == pytest.approx(0.1)


def test_blowups_share_of_error_is_reported(tmp_path):
    # One catastrophic chunk among many good ones must be shown to dominate
    # the episode MAE -- that is the thing the aggregate hides.
    n, H = 20, 4
    tgt = np.zeros((n, H, 3), np.float32)
    pred = np.zeros((n, H, 3), np.float32)
    pred[0, :, 2] = 0.050
    _episode(tmp_path, 0, pred, tgt)
    v = CA.blowups(tmp_path / "m", "val")["per_episode"][0]
    assert v["share_of_error"] > 0.9
    assert v["mae_excluding_blowups_mm"] == pytest.approx(0.0, abs=1e-6)
    assert v["mae_mm"] > 1.0


def test_a_large_motion_the_probe_actually_makes_is_not_a_blowup(tmp_path):
    # A real lift-off is not a failure. Only large predictions against a
    # stationary probe count.
    n, H = 6, 4
    tgt = np.zeros((n, H, 3), np.float32); tgt[2, :, 2] = 0.030
    pred = tgt.copy()
    _episode(tmp_path, 0, pred, tgt)
    assert CA.blowups(tmp_path / "m", "val")["per_episode"][0]["n_blowups"] == 0


def test_axis_profile_separates_axes_by_phase(tmp_path):
    n, H = 8, 4
    tgt = np.zeros((n, H, 3), np.float32)
    tgt[:4, :, 0] = 0.0005      # 0.5 mm x while sweeping
    tgt[4:, :, 2] = 0.040       # 40 mm z while approaching
    _episode(tmp_path, 0, np.zeros_like(tgt), tgt,
             phase=["sweeping"] * 4 + ["approach"] * 4)
    ax = CA.axis_profile(tmp_path / "m", "val")
    assert ax["sweeping"]["x"]["max"] == pytest.approx(0.5, abs=1e-3)
    assert ax["approach"]["z"]["max"] == pytest.approx(40.0, abs=1e-2)
    assert ax["sweeping"]["z"]["max"] == pytest.approx(0.0, abs=1e-6)


def test_missing_arrays_says_why(tmp_path):
    # The failure mode that cost us a diagnosis: eval run with --no-arrays.
    (tmp_path / "m" / "val").mkdir(parents=True)
    with pytest.raises(AssertionError, match="--no-arrays"):
        CA.blowups(tmp_path / "m", "val")


def test_seed_stability_distinguishes_deterministic_from_sampling(tmp_path):
    n, H = 10, 4
    tgt = np.zeros((n, H, 3), np.float32)
    a = np.zeros((n, H, 3), np.float32); a[2, :, 2] = 0.030
    b = np.zeros((n, H, 3), np.float32); b[2, :, 2] = 0.031   # same chunk
    ra = _episode(tmp_path / "A", 0, a, tgt)
    rb = _episode(tmp_path / "B", 0, b, tgt)
    s = CA.seed_stability(ra / "m", rb / "m", "val")
    assert s["recurrence"] == pytest.approx(1.0)

    c = np.zeros((n, H, 3), np.float32); c[7, :, 2] = 0.030   # different chunk
    rc = _episode(tmp_path / "C", 0, c, tgt)
    s2 = CA.seed_stability(ra / "m", rc / "m", "val")
    assert s2["recurrence"] == pytest.approx(0.0)


def test_example_chunks_report_millimetres_not_ratios(tmp_path):
    n, H = 6, 4
    tgt = np.zeros((n, H, 3), np.float32); tgt[:, :, 1] = 0.002
    pred = tgt.copy(); pred[1, :, 2] = 0.025
    _episode(tmp_path, 0, pred, tgt)
    rows = CA.example_chunks(tmp_path / "m", "val")
    assert rows and all(len(r["actual_mm"]) == 3 for r in rows)
    worst = [r for r in rows if r["label"] == "worst"][0]
    assert worst["miss_mm"] > 20
