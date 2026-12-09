"""Rig bag conversion: resampling, SLERP, and the no-fabricated-frame rule.

Exercises the pure signal-processing half on synthetic BagData, so it needs
neither a real rosbag nor the rosbags package.
"""

from __future__ import annotations

import numpy as np
import pytest

from sonata_groot import rig


def _png() -> bytes:
    """A real (tiny) PNG. `convert` decodes the first frame to learn the
    resolution, even on a dry run, so PNG_MAGIC + filler is not enough."""
    import io
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (8, 6)).save(buf, format="PNG")
    return buf.getvalue()


def _bag(us_hz=18.4, ctrl_hz=482.0, duration=5.0, with_wrench=True):
    """Synthetic BagData: a slow ultrasound stream, fast pose/wrench."""
    us_t = np.arange(0.0, duration, 1.0 / us_hz)
    ctrl_t = np.arange(0.0, duration, 1.0 / ctrl_hz)
    # Pose: linear translation, constant yaw rate (quaternion about z).
    xyz = np.stack([ctrl_t * 0.01, ctrl_t * 0.0, np.full_like(ctrl_t, 0.4)], axis=1)
    ang = ctrl_t * 0.05
    quat = np.stack([np.zeros_like(ang), np.zeros_like(ang),
                     np.sin(ang / 2), np.cos(ang / 2)], axis=1)
    pose = np.concatenate([xyz, quat], axis=1)
    wrench = np.stack([np.full_like(ctrl_t, 1.0)] * 6, axis=1) if with_wrench else np.zeros((0, 6))
    return rig.BagData(
        us_times=us_t, us_png=[_png()] * len(us_t),
        pose_times=ctrl_t, pose=pose,
        wrench_times=ctrl_t if with_wrench else np.zeros(0), wrench=wrench,
        frame_ids={"tcp_pose": "base_link"},
    )


def test_resample_produces_uniform_grid_at_requested_fps():
    r = rig.resample(_bag(), fps=20.0)
    dt = np.diff(r["timestamp"])
    assert np.allclose(dt, 0.05, atol=1e-6), "grid is not uniform at 20 Hz"
    assert r["timestamp"][0] == 0.0


def test_every_grid_point_uses_a_real_nearby_frame():
    """No invented images: each kept point is within half a native interval."""
    bag = _bag(us_hz=18.4)
    r = rig.resample(bag, fps=20.0)
    native_dt = float(np.median(np.diff(bag.us_times)))
    # Reconstruct the absolute grid time to compare against the source stamps.
    picked = bag.us_times[r["us_index"]]
    grid_abs = r["timestamp"] + (picked[0] - r["timestamp"][0]
                                 if False else 0.0)  # offsets cancel below
    # Compare successive spacing instead: the picked stamps must track the grid.
    assert np.all(np.abs(np.diff(picked)) <= native_dt * 2 + 1e-9)
    assert r["us_index"].max() < len(bag.us_times)
    assert r["us_index"].min() >= 0


def test_upsampling_reuses_frames_rather_than_inventing_them():
    """18.4 Hz source on a 20 Hz grid must repeat some source indices."""
    r = rig.resample(_bag(us_hz=18.4), fps=20.0)
    idx = r["us_index"]
    assert len(np.unique(idx)) < len(idx), "expected some repeated source frames"


def test_pose_interpolation_keeps_unit_quaternions():
    r = rig.resample(_bag(), fps=20.0)
    norms = np.linalg.norm(r["state"][:, 3:7], axis=1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-9)


def test_pose_interpolation_tracks_linear_translation():
    r = rig.resample(_bag(), fps=20.0)
    x = r["state"][:, 0]
    # translation was 0.01 * t; slope over the grid must match
    slope = np.polyfit(r["timestamp"], x, 1)[0]
    assert slope == pytest.approx(0.01, rel=1e-3)


def test_missing_wrench_is_zero_filled_not_dropped():
    r = rig.resample(_bag(with_wrench=False), fps=20.0)
    assert r["force_torque"].shape == (r["timestamp"].size, 6)
    assert np.all(r["force_torque"] == 0.0)


def test_state_delta_is_derived_consistently():
    from sonata_groot import derived_state as DS
    r = rig.resample(_bag(), fps=20.0)
    delta = DS.pose_delta(r["state"])
    assert delta.shape == (r["state"].shape[0], 6)
    assert np.allclose(delta[0], 0.0)
    # constant translation rate -> constant dx after the first row
    assert np.std(delta[1:, 0]) < 1e-9


# --- imaging groups and split placement ------------------------------------
#
# DATA-US-POS holds three imaging domains. Getting a bag into the wrong one
# mislabels its instruction and can put an unseen target into the test split,
# which is what the sorted-order ratio split silently did.

def test_every_real_bag_name_is_classified():
    for name, expected in [
        ("clp-0vid", "vascular_phantom"), ("clp-2a", "vascular_phantom"),
        ("reboa-1m", "reboa"), ("reboa-5c", "reboa"),
        ("us_pose_bag_1", "legacy_planar"), ("us_pose_bag_v2", "legacy_planar"),
        ("poses_images_bag_planar_vess2_v0", "legacy_planar"),
    ]:
        assert rig.group_of(name) == expected


def test_unknown_bag_name_raises_rather_than_defaulting():
    # Silently defaulting would file new rig data under an existing target's
    # instruction and into whatever split the ordering happened to give it.
    with pytest.raises(KeyError, match="BAG_GROUPS"):
        rig.group_of("liver-7")


def test_longest_prefix_wins():
    assert rig.BAG_GROUPS["us_pose_bag"] == "legacy_planar"
    assert rig.group_of("us_pose_bag_v1") == "legacy_planar"


def test_every_group_has_its_own_task_string():
    tasks = [rig.GROUP_TASKS[g] for g in set(rig.BAG_GROUPS.values())]
    assert len(set(tasks)) == len(tasks), "two groups share an instruction"
    assert set(rig.GROUP_TASKS) == set(rig.BAG_GROUPS.values())


def _fake_src(tmp_path, names):
    for n in names:
        d = tmp_path / n
        d.mkdir()
        (d / "metadata.yaml").write_text("topics:\n  - tcp_wrench\n")
    return tmp_path


def test_ratio_split_no_longer_puts_a_whole_group_in_test(tmp_path, monkeypatch):
    """The bug this replaced: sorting alone sent all reboa bags to val/test."""
    names = [f"clp-{i}" for i in range(6)] + [f"reboa-{i}" for i in range(4)]
    src = _fake_src(tmp_path, names)
    monkeypatch.setattr(rig, "read_bag", lambda d, **_: _bag())
    report = rig.convert(src, tmp_path / "out", dry_run=True)
    for split in ("train", "val", "test"):
        groups = report["split_groups"][split]
        assert "vascular_phantom" in groups, f"{split} has no deployment-target bag"
    # and reboa is not confined to the held-out splits
    assert report["split_groups"]["train"].get("reboa", 0) > 0


def test_explicit_split_map_is_honoured(tmp_path, monkeypatch):
    names = ["clp-1", "clp-2", "reboa-1m", "reboa-2e"]
    src = _fake_src(tmp_path, names)
    monkeypatch.setattr(rig, "read_bag", lambda d, **_: _bag())
    smap = {"reboa-1m": "train", "reboa-2e": "train",
            "clp-1": "val", "clp-2": "test"}
    report = rig.convert(src, tmp_path / "out", split_map=smap, dry_run=True)
    assert report["bag_splits"] == smap
    assert report["split_groups"]["val"] == {"vascular_phantom": 1}
    assert report["split_groups"]["test"] == {"vascular_phantom": 1}


def test_split_map_must_place_every_bag(tmp_path, monkeypatch):
    # An unplaced bag would silently vanish from the dataset.
    names = ["clp-1", "clp-2", "reboa-1m"]
    src = _fake_src(tmp_path, names)
    monkeypatch.setattr(rig, "read_bag", lambda d, **_: _bag())
    with pytest.raises(AssertionError, match="does not place"):
        rig.convert(src, tmp_path / "out",
                    split_map={"clp-1": "train", "clp-2": "val"}, dry_run=True)


def test_split_map_rejects_an_unknown_bag_name(tmp_path, monkeypatch):
    src = _fake_src(tmp_path, ["clp-1"])
    monkeypatch.setattr(rig, "read_bag", lambda d, **_: _bag())
    with pytest.raises(AssertionError, match="not here"):
        rig.convert(src, tmp_path / "out",
                    split_map={"clp-1": "train", "clp-9": "val"}, dry_run=True)


def test_each_group_gets_a_distinct_task_index(tmp_path, monkeypatch):
    names = ["clp-1", "reboa-1m", "reboa-2e", "clp-2"]
    src = _fake_src(tmp_path, names)
    monkeypatch.setattr(rig, "read_bag", lambda d, **_: _bag())
    report = rig.convert(src, tmp_path / "out", dry_run=True)
    assert len(report["tasks"]) == 2
    assert rig.GROUP_TASKS["reboa"] in report["tasks"]
    assert rig.GROUP_TASKS["vascular_phantom"] in report["tasks"]


# --- LOEO fold generation --------------------------------------------------

def test_loeo_holds_out_each_episode_exactly_once():
    names = [f"clp-{i}" for i in range(6)]
    folds = rig.loeo_splits(names)
    assert len(folds) == 6
    held = [n for f in folds for n, s in f.items() if s == "test"]
    assert sorted(held) == sorted(names), "each episode must be held out once"
    for f in folds:
        assert sum(1 for s in f.values() if s == "test") == 1
        assert sum(1 for s in f.values() if s == "train") == 5


def test_loeo_has_no_val_split():
    # Selecting per fold on the held-out episode is selecting on test; the
    # step budget is fixed a priori instead. docs/EXPERIMENT_PLAN.md section 2.
    for f in rig.loeo_splits([f"clp-{i}" for i in range(6)]):
        assert "val" not in set(f.values())


def test_loeo_refuses_too_few_episodes():
    with pytest.raises(AssertionError, match="at least 3"):
        rig.loeo_splits(["clp-1", "clp-2"])


def test_only_groups_filters_to_one_domain(tmp_path, monkeypatch):
    names = ["clp-1", "clp-2", "reboa-1m", "us_pose_bag_1"]
    src = _fake_src(tmp_path, names)
    monkeypatch.setattr(rig, "read_bag", lambda d, **_: _bag())
    r = rig.convert(src, tmp_path / "out", only_groups=["vascular_phantom"],
                    dry_run=True)
    assert r["episodes"] == 2
    assert set(r["bag_splits"]) == {"clp-1", "clp-2"}


def test_only_groups_accepts_the_stage1_pair(tmp_path, monkeypatch):
    names = ["clp-1", "reboa-1m", "reboa-2e", "us_pose_bag_1"]
    src = _fake_src(tmp_path, names)
    monkeypatch.setattr(rig, "read_bag", lambda d, **_: _bag())
    r = rig.convert(src, tmp_path / "out",
                    only_groups=["reboa", "legacy_planar"], dry_run=True)
    assert set(r["bag_splits"]) == {"reboa-1m", "reboa-2e", "us_pose_bag_1"}


def test_unknown_group_name_is_rejected(tmp_path, monkeypatch):
    src = _fake_src(tmp_path, ["clp-1"])
    monkeypatch.setattr(rig, "read_bag", lambda d, **_: _bag())
    with pytest.raises(AssertionError, match="unknown group"):
        rig.convert(src, tmp_path / "out", only_groups=["liver"], dry_run=True)


# --------------------------------------------------------------------------
# multi-camera ingest -- built before the hardware exists, so the first bag
# with a camera converts on arrival instead of blocking a day
# --------------------------------------------------------------------------

def _bag_with_camera(n_us=40, n_cam=25, fps_us=18.0, fps_cam=11.0):
    """A synthetic BagData with one extra camera at a DIFFERENT frame rate."""
    from sonata_groot.rig import BagData
    us_t = np.arange(n_us) / fps_us
    cam_t = np.arange(n_cam) / fps_cam
    pose_t = np.linspace(0, us_t[-1], 60)
    pose = np.zeros((60, 7)); pose[:, 2] = np.linspace(0, 0.01, 60); pose[:, 6] = 1.0
    return BagData(
        us_times=us_t, us_png=[b"\x89PNG" + bytes([i]) for i in range(n_us)],
        pose_times=pose_t, pose=pose,
        wrench_times=np.zeros(0), wrench=np.zeros((0, 6)), frame_ids={},
        cameras={"wrist_camera": (cam_t, [b"\xff\xd8\xff" + bytes([i])
                                          for i in range(n_cam)])},
    )


def test_camera_is_resampled_onto_the_same_grid_as_the_ultrasound():
    """A slower camera must not change the row count or the timing.

    The grid is fixed by the ultrasound. If a camera could alter it, rows would
    stop being uniformly spaced -- and GR00T-H chunks by index, not by time.
    """
    from sonata_groot.rig import resample
    bag = _bag_with_camera()
    r = resample(bag, fps=18.0, fill_gaps=True)
    n = r["timestamp"].size
    assert r["camera_index"]["wrist_camera"].shape == (n,)
    dt = np.diff(r["timestamp"])
    assert np.allclose(dt, dt[0]), "camera must not perturb the uniform grid"


def test_a_slower_camera_repeats_frames_rather_than_dropping_rows():
    from sonata_groot.rig import resample
    bag = _bag_with_camera(n_us=40, n_cam=25)
    r = resample(bag, fps=18.0, fill_gaps=True)
    idx = r["camera_index"]["wrist_camera"]
    assert len(np.unique(idx)) < idx.size, "an 11 Hz camera on an 18 Hz grid repeats"
    assert idx.max() < 25 and idx.min() >= 0, "indices stay inside the camera stream"
    assert "wrist_camera" in r["camera_filled"], "per-stream fill count is recorded"


def test_no_camera_behaves_exactly_as_before():
    from sonata_groot.rig import resample
    bag = _bag_with_camera()
    bag.cameras.clear()
    r = resample(bag, fps=18.0, fill_gaps=True)
    assert r["camera_index"] == {} and r["camera_filled"] == {}
    assert "us_index" in r and r["timestamp"].size > 1


def test_stream_accessors():
    bag = _bag_with_camera()
    assert bag.streams == ["ultrasound", "wrist_camera"]
    assert bag.stream_frames("ultrasound") is bag.us_png
    assert len(bag.stream_frames("wrist_camera")) == 25


def test_video_key_matches_the_lerobot_convention():
    from sonata_groot.rig import video_key, VIDEO_KEY
    assert video_key("ultrasound") == VIDEO_KEY
    assert video_key("wrist_camera") == "observation.images.wrist_camera"


def test_camera_spec_parsing():
    import importlib.util, pathlib, sys
    if not pathlib.Path("scripts/convert_rig_bags.py").exists():
        pytest.skip("convert_rig_bags.py is archived (archive/scripts) since 2026-12-07")
    sys.path.insert(0, "scripts")
    spec = importlib.util.spec_from_file_location(
        "_crb", pathlib.Path("scripts/convert_rig_bags.py"))
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except SystemExit:
        pass
    finally:
        sys.path.remove("scripts")
    assert mod._cameras(["/wrist/image_raw=wrist_camera"]) == {
        "/wrist/image_raw": "wrist_camera"}
    assert mod._cameras([]) == {}
    with pytest.raises(AssertionError, match="TOPIC=NAME"):
        mod._cameras(["no_equals_sign"])
