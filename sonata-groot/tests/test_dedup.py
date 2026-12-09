"""Deduplication: byte-identity confirmation, split rewrite, reversibility.

Pins the mechanism on a controlled synthetic dataset with a deliberate
cross-split duplicate. The real-data finding (SonATA 100 groups, 51 cross-split)
is verified separately; this checks the tool does the right, reversible thing.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from sonata_groot import dedup as D

pytest.importorskip("pandas", reason="needs a written dataset")
pytest.importorskip("pyarrow", reason="needs a written dataset")

from sonata_groot import writer as W
from test_writer import make_raw_episode, open_dataset


def test_ranges_to_string_compresses_and_gaps():
    assert D.ranges_to_string([0, 1, 2, 3]) == "0:3"
    assert D.ranges_to_string([0, 1, 3, 4, 4, 7]) == "0:1,3:4,7:7"
    assert D.ranges_to_string([]) == ""


def _dataset_with_cross_split_dup(tmp_path):
    """Six episodes; episode 0 and episode 5 are byte-identical.

    The writer's default splits already place episode 0 in train and episode 5
    in test (train 0:3, val 4:4, test 5:5), so the identical pair straddles the
    split boundary -- exactly the leakage the tool must remove.
    """
    writer = W.LeRobotWriter(tmp_path / "ours", robot_type="ur5e")
    for i in range(5):
        writer.add_episode(make_raw_episode(np.random.default_rng(200 + i),
                                            n_source=130 + 5 * i,
                                            sub_task=f"vessel {i}"))
    writer.add_episode(make_raw_episode(np.random.default_rng(200),  # == episode 0
                                        n_source=130, sub_task="vessel 0"))
    writer.close()
    return open_dataset(tmp_path / "ours")


def test_finds_the_identical_pair(tmp_path):
    ds = _dataset_with_cross_split_dup(tmp_path)
    groups = D.find_duplicate_groups(ds)
    assert any(0 in g and 5 in g for g in groups), groups
    # And they really are identical.
    for g in groups:
        if 0 in g:
            assert np.allclose(ds.absolute_pose(g[0]), ds.absolute_pose(g[1]))


def test_plan_keeps_lowest_and_drops_copy(tmp_path):
    ds = _dataset_with_cross_split_dup(tmp_path)
    p = D.plan(ds)
    assert 0 in p.keep and 5 in p.drop
    assert p.cross_split_groups, "the cross-split leak was not flagged"


def test_apply_removes_leak_and_is_reversible(tmp_path):
    ds = _dataset_with_cross_split_dup(tmp_path)
    info_path = ds.subset_root / "meta" / "info.json"
    before = info_path.read_text()

    result = D.apply_dedup(ds)
    assert result["n_episodes_dropped"] == 1
    # Reload and confirm episode 5 is now in no split (excluded), 0 remains.
    ds.info = json.loads(info_path.read_text())
    ds._split_convention_logged = None
    ds._episodes = None
    ranges = ds.split_ranges()
    all_assigned = set(int(e) for idx in ranges.values() for e in idx.tolist())
    assert 5 not in all_assigned and 0 in all_assigned

    # Backup exists and restoring it undoes the change.
    backup = info_path.with_suffix(".json.predup")
    assert backup.exists()
    assert (ds.subset_root / "meta" / "dedup.json").exists()
    info_path.write_text(backup.read_text())
    assert info_path.read_text() == before


def test_no_duplicates_is_a_noop(tmp_path):
    writer = W.LeRobotWriter(tmp_path / "ours", robot_type="ur5e")
    for i in range(4):
        writer.add_episode(make_raw_episode(np.random.default_rng(300 + i),
                                            n_source=130, sub_task=f"v{i}"))
    writer.close()
    ds = open_dataset(tmp_path / "ours")
    result = D.apply_dedup(ds)
    assert result["n_episodes_dropped"] == 0
    assert not (ds.subset_root / "meta" / "info.json.predup").exists()
