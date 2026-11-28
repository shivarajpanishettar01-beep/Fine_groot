import numpy as np

from sonata_groot import image_swap as S


def test_chunk_mm_translation_only_in_mm():
    a = np.zeros((16, 9)); b = np.zeros((16, 9)); b[:, 0] = 0.002; b[:, 5] = 9.0
    assert abs(S.chunk_mm(a, b) - 2.0) < 1e-9


def test_partner_map_never_self_and_within_group():
    p = S.partner_map({"v1": [0, 1, 2, 3], "v2": [10, 11]})
    assert all(k != v for k, v in p.items())
    assert {p[0], p[1], p[2], p[3]} <= {0, 1, 2, 3} and p[10] == 11 and p[11] == 10


def test_nearest_t():
    assert S.nearest_t([0, 25, 50], 30) == 25


def test_summarise_detects_no_image_use():
    rows = [{"mode": "all", "phase": "sweeping", "episode": e, "change_mm": 0.0,
             "err_base_mm": 1.0, "err_swap_mm": 1.0} for e in range(6)]
    r = S.summarise(rows)["all"]["all"]
    assert r["change_mm_median"] == 0.0 and r["err_increase_mm_per_episode"] == 0.0
