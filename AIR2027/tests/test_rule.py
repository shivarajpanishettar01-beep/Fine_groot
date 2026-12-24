import numpy as np

from bifdet.detection.rule import events_from_scores, match_events
from bifdet.eval.robot_metrics import replay_episode, robot_metrics
import pandas as pd


def test_crossing_and_refractory():
    t = np.arange(0, 5, 0.1)
    s = np.zeros_like(t)
    s[(t >= 1.0) & (t < 1.2)] = 1      # crossing at 1.0
    s[(t >= 1.5) & (t < 1.6)] = 1      # 0.5 s later: inside refractory, ignored
    s[(t >= 3.0) & (t < 3.5)] = 1      # crossing at 3.0
    ev = events_from_scores(s, t, theta=0.5, refractory_s=1.0)
    assert [round(e.t, 1) for e in ev] == [1.0, 3.0]


def test_staying_above_is_one_event():
    t = np.arange(0, 3, 0.1)
    ev = events_from_scores(np.ones_like(t), t, theta=0.5)
    assert len(ev) == 1 and ev[0].t == 0.0


def test_match_tp_fp_fn():
    t = np.arange(0, 10, 0.1)
    s = np.zeros_like(t)
    s[(t >= 2.4) & (t < 2.6)] = 1      # TP for onset 2.0 (within 1 s)
    s[(t >= 6.0) & (t < 6.2)] = 1      # FP
    ev = events_from_scores(s, t, 0.5)
    m = match_events(ev, onsets=[2.0, 8.0], tol_s=1.0)
    assert (m.n_tp, m.n_fp, m.n_fn) == (1, 1, 1)
    assert m.fn == [8.0]


def test_robot_metrics_definitions():
    t = np.arange(0, 60, 0.5)
    s = np.zeros_like(t)
    s[(t >= 10) & (t < 15)] = 1
    tgt = replay_episode(t, s, [(10.0, 20.0)], theta=0.5)
    s2 = np.zeros_like(t)
    s2[(t >= 30) & (t < 31)] = 1
    non = replay_episode(t, s2, [], theta=0.5)
    r = robot_metrics(pd.DataFrame([tgt, non]))
    assert r["detection_success"] == 1.0
    assert r["wrong_vein_fp_rate"] == 1.0
    assert r["time_to_detection_mean"] == 0.0
    assert r["detection_stability"] == (np.sum((t >= 10) & (t < 15)) / np.sum((t >= 10) & (t <= 20)))
    search_min = (len(t) - np.sum((t >= 10) & (t <= 20)) + len(t)) * 0.5 / 60
    assert abs(r["fp_per_min"] - 1 / search_min) < 1e-9


def _events(*times):
    t = np.arange(0, 20, 0.1)
    s = np.zeros_like(t)
    for x in times:
        s[(t >= x - 1e-9) & (t < x + 0.25)] = 1
    return t, s, events_from_scores(s, t, 0.5)


def test_detection_while_the_branches_join_is_the_true_one():
    _, _, ev = _events(4.0, 6.0, 12.0)
    m = match_events(ev, onsets=[8.0], joining=[(3.5, 7.9)])
    assert m.n_tp == 1 and round(m.tp[0][1].t, 1) == 4.0
    assert [round(e.t, 1) for e in m.fp] == [12.0] and m.n_fn == 0       # the one at 6 s is ignored
    assert match_events(ev, onsets=[8.0]).n_tp == 0                      # the pilot's rule


def test_joining_that_does_not_lead_into_the_view_only_removes_the_false_alarm():
    _, _, ev = _events(4.0)
    m = match_events(ev, onsets=[8.0], joining=[(3.5, 5.0)])
    assert (m.n_tp, m.n_fp, m.n_fn) == (0, 0, 1)


def test_joining_is_not_search_time():
    t, s, _ = _events(4.0)
    a, b = replay_episode(t, s, [], 0.5), replay_episode(t, s, [], 0.5, joining=[(3.0, 8.0)])
    assert (a["n_fp"], b["n_fp"]) == (1, 0) and b["search_min"] < a["search_min"]
