"""Unit tests for the us_teleop converter's numeric helpers (synthetic data, no bags)."""

import numpy as np

from sonata_groot import us_teleop as U


def test_vein_task():
    assert U.vein_task("vein_2") == "Scan vein 2 with the ultrasound probe."


def test_make_grid_is_uniform_and_inside_overlap():
    g = U.make_grid([0.0, 0.13, 0.05], [10.0, 9.9, 9.95], 15.0)
    assert g[0] == 0.13 and g[-1] <= 9.9
    assert np.allclose(np.diff(g), 1 / 15.0)


def test_nearest_index_picks_closest_frame():
    src = np.array([0.0, 0.1, 0.2, 0.3])
    grid = np.array([0.0, 0.04, 0.06, 0.149, 0.31])
    assert U.nearest_index(src, grid).tolist() == [0, 0, 1, 1, 3]


def test_resample_uses_header_clock_and_interpolates():
    t = 1.795e9 + np.linspace(0, 2, 101)          # epoch-scale header stamps
    rel = t - t[0]
    pose = np.zeros((101, 7)); pose[:, 0] = rel; pose[:, 6] = 1.0    # x = t metres, identity quat
    wrench = np.zeros((101, 6)); wrench[:, 2] = 3.0 * rel
    img_t = t[0] + np.arange(0.05, 1.95, 1 / 27.4)
    data = {"pose_t": t, "pose": pose, "wrench_t": t, "wrench": wrench,
            "img_t": {"ultrasound": img_t}, "img": {"ultrasound": [None] * len(img_t)}}
    r = U.resample_episode(data, 15.0)
    assert np.allclose(np.diff(r["grid"]), 1 / 15.0)
    assert np.allclose(r["state"][:, 0], r["grid"], atol=1e-9)
    assert np.allclose(r["force_torque"][:, 2], 3.0 * r["grid"], atol=1e-9)
    assert r["img_offset"]["ultrasound"].max() <= 0.5 / 27.4 + 1e-9


def test_plan_episodes_splits_by_session(tmp_path):
    hdr = "episode,outcome\n"
    for vein, sess, rows in [("vein_1", "s1", "1,success\n2,discard\n3,failure\n"),
                             ("vein_1", "s2", "1,recovery\n2,success\n")]:
        d = tmp_path / vein / sess
        d.mkdir(parents=True)
        (d / "episodes.csv").write_text(hdr + rows)
    eps = U.plan_episodes([tmp_path / "vein_1" / "s1", tmp_path / "vein_1" / "s2"],
                          {("vein_1", "s1")})
    assert [(e.session, e.episode, e.split) for e in eps] == [
        ("s1", 1, "train"), ("s2", 1, "test"), ("s2", 2, "test"), ("s1", 3, "failure")]
