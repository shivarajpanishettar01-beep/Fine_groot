"""Data-quality analysis: detectors on a controlled synthetic dataset.

Writes a dataset containing a deliberate byte-identical duplicate episode and
checks the near-duplicate detector finds it, that split integrity is clean, that
the report is deterministic and JSON-serialisable, and unit-checks the per-step
rotation helper. The real-data duplicate finding (SonATA episodes 82/2395 etc.)
is verified separately; this pins the mechanism.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

pytest.importorskip("pandas", reason="needs a written dataset")
pytest.importorskip("pyarrow", reason="needs a written dataset")

from sonata_groot import actions as A
from sonata_groot import data_quality as DQ
from sonata_groot import writer as W

from test_writer import make_raw_episode, open_dataset


def _write_with_duplicate(tmp_path):
    """Six episodes, two of which (0 and 5) are byte-identical by construction."""
    writer = W.LeRobotWriter(tmp_path / "ours", robot_type="ur5e")
    episodes = []
    for i in range(5):
        episodes.append(make_raw_episode(np.random.default_rng(100 + i),
                                         n_source=140 + 10 * i,
                                         sub_task=f"vessel {i} - forearm"))
    # A byte-identical copy of episode 0: same seed, same args.
    episodes.append(make_raw_episode(np.random.default_rng(100),
                                     n_source=140, sub_task="vessel 0 - forearm"))
    for ep in episodes:
        writer.add_episode(ep)
    writer.close()
    return open_dataset(tmp_path / "ours")


def test_detects_the_injected_duplicate(tmp_path):
    dataset = _write_with_duplicate(tmp_path)
    report = DQ.analyse(dataset)
    # Some group must contain two episodes with identical poses.
    assert report.duplicate_groups, "the injected duplicate was not found"
    flat = {e for g in report.duplicate_groups for e in g}
    # Verify at least one flagged group is a true byte-identical pair.
    found_identical = False
    for group in report.duplicate_groups:
        a, b = group[0], group[1]
        if np.allclose(dataset.absolute_pose(a), dataset.absolute_pose(b)):
            found_identical = True
    assert found_identical, f"flagged groups are not identical: {report.duplicate_groups}"


def test_split_integrity_clean_and_deterministic(tmp_path):
    dataset = _write_with_duplicate(tmp_path)
    r1 = DQ.analyse(dataset)
    r2 = DQ.analyse(dataset)
    assert r1.split_overlap == {} or all(not v for v in r1.split_overlap.values())
    assert r1.to_dict() == r2.to_dict(), "analysis is not deterministic"
    # Serialisable.
    json.dumps(r1.to_dict())


def test_no_false_short_or_missing(tmp_path):
    dataset = _write_with_duplicate(tmp_path)
    report = DQ.analyse(dataset, horizon=50)
    assert report.missing_labels == []
    # 140-frame episodes admit horizon-50 chunks, so none are "too short".
    assert report.too_short == []


def test_per_step_rot_deg_identity_and_right_angle():
    identity = np.tile(A.ROT6D_IDENTITY, (3, 1))
    np.testing.assert_allclose(DQ._per_step_rot_deg(identity), 0.0, atol=1e-9)
    r90 = A.euler_to_rot6d(np.array([[0.0, 0.0, np.pi / 2]]))
    assert DQ._per_step_rot_deg(r90)[0] == pytest.approx(90.0, abs=1e-6)
