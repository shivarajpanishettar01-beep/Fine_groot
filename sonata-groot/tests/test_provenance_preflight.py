"""Launch-time provenance: a clean commit and a hash of what was actually read.

A run that records a `-dirty` SHA names no recoverable state, and a run that
records a split by NAME does not record which episodes that name resolved to.
Both have already cost this project a result.
"""

from __future__ import annotations

import json
import subprocess

import pytest

from sonata_groot import runconfig as R


def _repo(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    for k, v in (("user.email", "t@t"), ("user.name", "t")):
        subprocess.run(["git", "-C", str(tmp_path), "config", k, v], check=True)
    (tmp_path / "a.txt").write_text("one")
    subprocess.run(["git", "-C", str(tmp_path), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "commit", "-qm", "init"], check=True)
    return tmp_path


def test_a_clean_tree_is_left_alone(tmp_path):
    repo = _repo(tmp_path)
    before = R.git_commit(repo)
    assert R.ensure_committed(repo) == before
    assert "-dirty" not in R.git_commit(repo)


def test_a_dirty_tree_is_committed_and_the_sha_is_clean(tmp_path):
    repo = _repo(tmp_path)
    (repo / "a.txt").write_text("two")
    assert "-dirty" in (R.git_commit(repo) or "")
    head = R.ensure_committed(repo, message="launch")
    assert head and "-dirty" not in head
    assert R.git_commit(repo) == head


def test_allow_dirty_records_the_dirt_instead_of_committing(tmp_path):
    repo = _repo(tmp_path)
    (repo / "a.txt").write_text("three")
    before = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                            capture_output=True, text=True, check=True).stdout.strip()
    head = R.ensure_committed(repo, allow_dirty=True)
    assert head and head.endswith("-dirty")
    after = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                           capture_output=True, text=True, check=True).stdout.strip()
    assert after == before, "allow_dirty must not commit"


def test_outside_a_repository_it_reports_rather_than_raises(tmp_path):
    assert R.ensure_committed(tmp_path) is None


class _Ep:
    def __init__(self, index, split):
        self.index = index
        self.split = split


class _DS:
    def __init__(self, eps):
        self._eps = eps

    def episodes(self):          # a METHOD, like SonataDataset
        return self._eps


def test_split_hashes_calls_the_episodes_method():
    """The bug this test exists for: `episodes` is callable, not a sequence."""
    h = R.split_hashes(_DS([_Ep(3, "train"), _Ep(1, "train"), _Ep(9, "val")]))
    assert set(h) == {"train", "val"}
    assert h["train"]["n_episodes"] == 2
    assert h["train"]["first"] == 1 and h["train"]["last"] == 3


def test_the_hash_is_order_independent_but_content_sensitive():
    a = R.split_hashes(_DS([_Ep(1, "train"), _Ep(2, "train")]))
    b = R.split_hashes(_DS([_Ep(2, "train"), _Ep(1, "train")]))
    c = R.split_hashes(_DS([_Ep(1, "train"), _Ep(3, "train")]))
    assert a["train"]["sha256"] == b["train"]["sha256"], "order must not matter"
    assert a["train"]["sha256"] != c["train"]["sha256"], "content must"


def test_a_dropped_episode_changes_the_hash():
    """The failure mode: a filter changes and 'same splits' silently is not."""
    full = R.split_hashes(_DS([_Ep(i, "train") for i in range(10)]))
    filtered = R.split_hashes(_DS([_Ep(i, "train") for i in range(10) if i != 4]))
    assert full["train"]["sha256"] != filtered["train"]["sha256"]
    assert filtered["train"]["n_episodes"] == 9


def test_raw_dict_rows_are_accepted_too():
    class _D:
        episodes = [{"episode_index": 5, "split": "test"}]
    h = R.split_hashes(_D())
    assert h["test"]["n_episodes"] == 1


def test_a_broken_dataset_is_recorded_never_fatal():
    class _Bad:
        @property
        def episodes(self):
            raise RuntimeError("no")
    assert "error" in R.split_hashes(_Bad())
