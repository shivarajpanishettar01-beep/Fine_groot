"""Multi-dataset (co-training) config building + checkpoint retention. Pure logic."""

from __future__ import annotations

import pytest

from sonata_groot import checkpoints as C
from sonata_groot import train as T
from sonata_groot.embodiment import EmbodimentConfig


# --------------------------------------------------------------------------
# Co-training config
# --------------------------------------------------------------------------


def _tum():
    return EmbodimentConfig(tag="TUM_SONATA_FRANKA", streams=["ultrasound"],
                            rotation_format="euler", action_horizon=50,
                            state_dropout_prob=1.0)


def _hkbu():
    return EmbodimentConfig(tag="NEW_EMBODIMENT", streams=["ultrasound"],
                            rotation_format="quat", action_horizon=16,
                            state_dropout_prob=1.0, proprioceptive_state_keys=[])


def test_multi_config_has_one_entry_per_dataset_and_dropout_map():
    specs = [
        {"dataset_path": "/data/tum", "embodiment_cfg": _tum(), "mix_ratio": 1.0},
        {"dataset_path": "/data/hkbu", "embodiment_cfg": _hkbu(), "mix_ratio": 2.0},
    ]
    cfg = T.build_multi_train_config(specs, {"include_splits": ["train"],
                                             "output_dir": "runs/x"})
    entries = cfg["data"]["datasets"]
    assert [e["embodiment_tag"] for e in entries] == ["tum_sonata_franka", "new_embodiment"]
    assert entries[1]["mix_ratio"] == 2.0
    assert all(e["include_splits"] == ["train"] for e in entries)
    assert cfg["model"]["state_dropout_prob_per_embodiment"] == {
        "tum_sonata_franka": 1.0, "new_embodiment": 1.0
    }
    # Backbone still frozen; single-dataset build is unchanged shape.
    assert cfg["model"]["tune_llm"] is False


def test_multi_config_rejects_colliding_tags():
    specs = [
        {"dataset_path": "/data/a", "embodiment_cfg": _hkbu()},
        {"dataset_path": "/data/b", "embodiment_cfg": _hkbu()},   # same tag
    ]
    with pytest.raises(AssertionError, match="distinct tags"):
        T.build_multi_train_config(specs, {})


def test_launch_argv_registers_each_embodiment():
    argv = T.build_launch_argv("/tmp/cfg.yaml", 1,
                               embodiment_configs=["a.yaml", "b.yaml"])
    assert argv.count("--embodiment-config") == 2
    assert "a.yaml" in argv and "b.yaml" in argv


# --------------------------------------------------------------------------
# Checkpoint retention
# --------------------------------------------------------------------------


def _make_run(tmp_path, steps):
    for s in steps:
        d = tmp_path / f"checkpoint-{s}"
        d.mkdir()
        (d / "model.safetensors").write_bytes(b"w")
    (tmp_path / "not-a-checkpoint").mkdir()
    return tmp_path


def test_keeps_best_and_deletes_worse(tmp_path):
    run = _make_run(tmp_path, [1000, 2000, 3000])
    scores = {1000: 12.0, 2000: 8.5, 3000: 10.0}
    rep = C.prune(run, scores, keep_last=0, apply=False)
    assert rep.best_step == 2000
    assert rep.dry_run is True
    assert set(rep.deleted) == {1000, 3000}
    # dry-run left everything on disk
    assert (run / "checkpoint-1000").exists()


def test_apply_deletes_and_keeps_best_plus_recent(tmp_path):
    run = _make_run(tmp_path, [1000, 2000, 3000])
    scores = {1000: 12.0, 2000: 8.5, 3000: 10.0}
    rep = C.prune(run, scores, keep_last=1, apply=True)   # keep best(2000) + latest(3000)
    assert set(rep.kept) == {2000, 3000}
    assert rep.deleted == [1000]
    assert not (run / "checkpoint-1000").exists()
    assert (run / "checkpoint-2000").exists() and (run / "checkpoint-3000").exists()


def test_unscored_checkpoints_are_kept(tmp_path):
    run = _make_run(tmp_path, [1000, 2000, 3000])
    rep = C.prune(run, {1000: 12.0, 2000: 8.5}, keep_last=0, apply=False)  # 3000 unscored
    assert 3000 in rep.kept_unscored
    assert 3000 not in rep.deleted


def test_never_deletes_everything(tmp_path):
    run = _make_run(tmp_path, [1000])
    # Only one checkpoint and it is the best -> nothing to delete, no error.
    rep = C.prune(run, {1000: 5.0}, keep_last=0, apply=True)
    assert rep.deleted == []
    assert (run / "checkpoint-1000").exists()


def _make_full_checkpoint(d):
    """A ZeRO-2-shaped checkpoint: weights + resume-only optimizer state."""
    d.mkdir(parents=True, exist_ok=True)
    (d / "model.safetensors").write_bytes(b"w" * 2000)
    (d / "config.json").write_text("{}")
    gs = d / "global_step500"
    gs.mkdir()
    (gs / "zero_pp_rank_0_mp_rank_00_optim_states.pt").write_bytes(b"o" * 9000)
    (d / "optimizer.pt").write_bytes(b"o" * 500)
    return d


def test_strip_optimizer_keeps_weights_drops_resume_state(tmp_path):
    d = _make_full_checkpoint(tmp_path / "checkpoint-500")
    rep = C.strip_optimizer(d, apply=True)
    assert (d / "model.safetensors").exists() and (d / "config.json").exists()
    assert not (d / "global_step500").exists()
    assert not (d / "optimizer.pt").exists()
    assert rep["freed_bytes"] == 9500
    assert rep["resumable_after"] is False


def test_strip_optimizer_dry_run_changes_nothing(tmp_path):
    d = _make_full_checkpoint(tmp_path / "checkpoint-500")
    rep = C.strip_optimizer(d, apply=False)
    assert rep["dry_run"] is True
    assert (d / "global_step500").exists() and (d / "optimizer.pt").exists()
    assert "global_step500" in rep["removed"]


def test_strip_optimizer_refuses_without_weights(tmp_path):
    d = tmp_path / "not-a-checkpoint"
    d.mkdir()
    (d / "optimizer.pt").write_bytes(b"o")
    with pytest.raises(AssertionError, match="refusing to strip"):
        C.strip_optimizer(d, apply=True)


def test_higher_better_metric(tmp_path):
    run = _make_run(tmp_path, [1000, 2000])
    rep = C.prune(run, {1000: 0.7, 2000: 0.9}, lower_is_better=False,
                  keep_last=0, apply=False)
    assert rep.best_step == 2000


# --------------------------------------------------------------------------
# keep_best: the "keep the top two, delete the rest" policy
# --------------------------------------------------------------------------


def test_keep_best_two_keeps_the_runner_up(tmp_path):
    run = _make_run(tmp_path, [2000, 4000, 6000, 8000])
    scores = {2000: 12.0, 4000: 9.2, 6000: 9.5, 8000: 11.0}
    rep = C.prune(run, scores, keep_best=2, keep_last=0, apply=False)
    assert rep.kept_best == [4000, 6000]
    assert rep.kept == [4000, 6000]
    assert rep.deleted == [2000, 8000]
    assert rep.best_step == 4000


def test_keep_best_two_applies(tmp_path):
    run = _make_run(tmp_path, [2000, 4000, 6000, 8000])
    scores = {2000: 12.0, 4000: 9.2, 6000: 9.5, 8000: 11.0}
    rep = C.prune(run, scores, keep_best=2, keep_last=0, apply=True)
    left = sorted(C.find_checkpoints(run))
    assert left == [4000, 6000]
    assert not rep.dry_run


def test_keep_best_two_plus_latest_is_three_when_latest_is_worst(tmp_path):
    # keep_last is additive, not a substitute: asking for the top two AND a
    # resumable latest keeps three when the latest is not itself top two.
    run = _make_run(tmp_path, [2000, 4000, 6000, 8000])
    scores = {2000: 12.0, 4000: 9.2, 6000: 9.5, 8000: 11.0}
    rep = C.prune(run, scores, keep_best=2, keep_last=1, apply=False)
    assert rep.kept == [4000, 6000, 8000]
    assert rep.deleted == [2000]


def test_keep_best_default_is_unchanged_behaviour(tmp_path):
    run = _make_run(tmp_path, [1000, 2000, 3000])
    scores = {1000: 12.0, 2000: 8.5, 3000: 9.0}
    assert C.prune(run, scores, keep_last=0, apply=False).kept == [2000]


def test_keep_best_breaks_ties_toward_the_earlier_step(tmp_path):
    run = _make_run(tmp_path, [2000, 4000, 6000])
    rep = C.prune(run, {2000: 9.0, 4000: 9.0, 6000: 9.0},
                  keep_best=2, keep_last=0, apply=False)
    assert rep.kept_best == [2000, 4000]


def test_keep_best_never_deletes_an_unscored_checkpoint(tmp_path):
    # An unscored checkpoint is not "worse" -- it is unknown, and the tool
    # refuses to guess. Asking for the top two still keeps it.
    run = _make_run(tmp_path, [2000, 4000, 6000])
    rep = C.prune(run, {2000: 12.0, 4000: 9.2}, keep_best=2, keep_last=0,
                  apply=False)
    assert 6000 in rep.kept_unscored
    assert rep.deleted == []


def test_keep_best_higher_better_metric(tmp_path):
    run = _make_run(tmp_path, [1000, 2000, 3000])
    rep = C.prune(run, {1000: 0.7, 2000: 0.9, 3000: 0.8},
                  lower_is_better=False, keep_best=2, keep_last=0, apply=False)
    assert rep.kept_best == [2000, 3000]


def test_keep_best_larger_than_the_run_keeps_everything_scored(tmp_path):
    run = _make_run(tmp_path, [1000, 2000])
    rep = C.prune(run, {1000: 9.0, 2000: 8.0}, keep_best=5, keep_last=0,
                  apply=False)
    assert rep.deleted == []


def test_keep_best_rejects_zero(tmp_path):
    run = _make_run(tmp_path, [1000, 2000])
    with pytest.raises(AssertionError, match="keep_best must be at least 1"):
        C.prune(run, {1000: 9.0, 2000: 8.0}, keep_best=0, apply=False)
