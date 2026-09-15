"""Paired-fold statistics: the instrument that decides which arm wins."""

from __future__ import annotations

import pytest

from sonata_groot import foldstats as F


def test_sign_test_two_sided_exact_values():
    # 6/6 is the only outcome at n=6 that reaches conventional significance.
    assert F.sign_test([-1.0] * 6)["p_value"] == pytest.approx(2 / 64)
    assert F.sign_test([-1.0] * 5 + [1.0])["p_value"] == pytest.approx(14 / 64)
    assert F.sign_test([-1.0] * 4 + [1.0] * 2)["p_value"] == pytest.approx(44 / 64)
    assert F.sign_test([-1.0] * 3 + [1.0] * 3)["p_value"] == pytest.approx(1.0)


def test_sign_test_is_two_sided_not_one_sided():
    # Guards the exact error this file was written after: 5/6 one-sided is
    # 0.109, two-sided is 0.219. Quoting the one-sided number overstates.
    assert F.sign_test([-1.0] * 5 + [1.0])["p_value"] > 0.2


def test_ties_are_dropped_not_counted():
    r = F.sign_test([-1.0, -1.0, 0.0, 1.0])
    assert r["n"] == 3 and r["ties_dropped"] == 1


def test_mismatched_folds_are_an_error():
    # An unpaired comparison is the thing this module exists to prevent.
    with pytest.raises(AssertionError, match="folds do not match"):
        F.compare_arms({"f0": 1.0, "f1": 2.0}, {"f0": 1.0}, a_name="A", b_name="B")


def test_consistent_win_larger_than_spread_declares_a_winner():
    a = {f"f{i}": 1.0 + 0.01 * i for i in range(6)}   # tight, low
    b = {f"f{i}": 3.0 + 0.01 * i for i in range(6)}   # tight, high
    c = F.compare_arms(a, b, a_name="vision", b_name="state")
    assert c.sign["wins"] == 6
    assert c.winner == "vision"


def test_consistent_win_smaller_than_spread_declares_nothing():
    # A wins every fold, but by far less than episodes differ from each other.
    # This is the realistic rig case and it must NOT be called a win.
    a = {f"f{i}": 1.0 + 0.5 * i for i in range(6)}
    b = {f"f{i}": 1.01 + 0.5 * i for i in range(6)}
    c = F.compare_arms(a, b, a_name="vision", b_name="state")
    assert c.sign["wins"] == 6
    assert c.winner is None
    assert "no difference detected" in c.reason


def test_split_decision_declares_nothing():
    a = {f"f{i}": (1.0 if i % 2 else 5.0) for i in range(6)}
    b = {f"f{i}": (5.0 if i % 2 else 1.0) for i in range(6)}
    assert F.compare_arms(a, b).winner is None


def test_table_renders_with_and_without_baseline():
    a = {f"f{i}": 1.0 + i for i in range(6)}
    b = {f"f{i}": 2.0 + i for i in range(6)}
    c = F.compare_arms(a, b, a_name="A", b_name="B")
    assert "NO DIFFERENCE DETECTED" in F.format_table(c) or c.winner
    base = {f"f{i}": 0.5 + i for i in range(6)}
    out = F.format_table(c, baseline=base)
    assert "copy_last" in out and "sign test" in out


def test_spread_is_range_not_stdev():
    assert F.spread([1.0, 2.0, 5.0]) == 4.0
    assert F.spread([]) == 0.0
