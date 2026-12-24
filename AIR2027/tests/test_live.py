"""The live detector must decide exactly as the offline one."""
from types import SimpleNamespace

import numpy as np
import pytest

from bifdet.data.frames import SIZE, match_training_shape, to_model_size
from bifdet.detection.rule import events_from_scores
from bifdet.heads.logistic import make_head
from bifdet.live import Frame, LatestFrame, LinearHead, OnlineRule, Recorder, decode_image, load_detector, save_detector


def test_online_rule_equals_offline_rule():
    rng = np.random.default_rng(0)
    for _ in range(50):
        t = np.cumsum(rng.uniform(0.02, 0.12, 400))
        s = np.clip(np.cumsum(rng.normal(0, 0.15, 400)) % 1.0, 0, 1)
        rule = OnlineRule(0.5, 1.0)
        live = [i for i in range(len(t)) if rule.update(t[i], s[i])]
        assert live == [e.frame for e in events_from_scores(s, t, 0.5, 1.0)]


def test_first_frame_above_threshold_fires():
    assert OnlineRule(0.5).update(0.0, 0.9)


def test_head_equals_scikit_learn(tmp_path):
    rng = np.random.default_rng(1)
    x, y = rng.normal(size=(200, 12)), rng.integers(0, 2, 200)
    pipe = make_head()
    pipe.fit(x, y)
    head = LinearHead.from_pipeline(pipe)
    np.testing.assert_allclose(head.score(x), pipe.predict_proba(x)[:, 1], rtol=1e-9)
    save_detector(tmp_path / "d", head, head, {"theta": 0.5})
    again, _, info = load_detector(tmp_path / "d")
    np.testing.assert_array_equal(again.score(x), head.score(x))
    assert info["theta"] == 0.5 and len(info["id"]) == 16


def test_odd_frame_gets_a_black_border_and_other_shapes_are_refused():
    f = np.full((799, 793), 7, np.uint8)
    g = match_training_shape(f, (800, 794))
    assert g.shape == (800, 794) and g[-1].max() == 0 and g[:, -1].max() == 0 and (g[:799, :793] == 7).all()
    with pytest.raises(ValueError, match="training videos"):
        match_training_shape(f, (480, 640))
    assert match_training_shape(f, (480, 640), "pad").shape == (480, 640)
    assert to_model_size(match_training_shape(f, (480, 640), "stretch")).shape == SIZE


def test_decode_image_drops_row_padding():
    img = np.arange(12, dtype=np.uint8).reshape(3, 4)
    msg = SimpleNamespace(encoding="mono8", height=3, width=4, step=6, data=np.pad(img, ((0, 0), (0, 2))).tobytes())
    np.testing.assert_array_equal(decode_image(msg), img)


def test_only_the_newest_frame_is_kept():
    box, img = LatestFrame(), np.zeros((2, 2), np.uint8)
    for i in range(3):
        box.put(Frame(i, float(i), 0.0, img))
    assert box.take(0.01).number == 2
    assert box.take(0.01) is None


def test_recorder_keeps_every_frame_and_never_overwrites(tmp_path):
    rec, img = Recorder(tmp_path / "scan_001", {"scan": 1}), np.zeros((4, 4), np.uint8)
    for i in range(5):
        rec.frame(Frame(i, float(i), 0.0, img))
    rec.score(Frame(4, 4.0, 0.0, img), 4.0, 0.3, False, 20.0)
    rec.close("complete")
    assert len(list((tmp_path / "scan_001/frames").glob("*.png"))) == 5
    assert rec.info["status"] == "complete"
    with pytest.raises(FileExistsError):
        Recorder(tmp_path / "scan_001", {"scan": 1})
