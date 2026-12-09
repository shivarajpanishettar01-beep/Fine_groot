"""Phase 0 provenance and capture: model hashes, console tee, env snapshot.

These close the audit's soft spots directly -- "which model produced these
numbers" (a resolved path + a sha256 per weight shard, in every manifest) and
"no logs survived the last run" (a console tee and an environment snapshot per
run directory). All pure-logic, no dataset or GPU.
"""

from __future__ import annotations

import json
import logging

import pytest

from sonata_groot import results as Rz
from sonata_groot import runconfig as R


# -- model provenance ------------------------------------------------------


def _fake_checkpoint(tmp_path, step: int = 16000, shards: int = 1):
    ckpt = tmp_path / f"checkpoint-{step}"
    ckpt.mkdir()
    for i in range(shards):
        name = "model.safetensors" if shards == 1 else f"model-{i:05d}-of-{shards:05d}.safetensors"
        (ckpt / name).write_bytes(f"weights-{i}".encode())
    (ckpt / "trainer_state.json").write_text(json.dumps({"global_step": step}))
    return ckpt


def test_model_provenance_records_path_step_and_hashes(tmp_path):
    ckpt = _fake_checkpoint(tmp_path, step=16000, shards=2)
    prov = R.model_provenance(ckpt)

    assert prov["checkpoint_name"] == "checkpoint-16000"
    assert prov["global_step"] == 16000
    assert prov["n_weight_shards"] == 2
    assert len(prov["safetensors_sha256"]) == 2
    assert all(len(h) == 64 for h in prov["safetensors_sha256"].values())


def test_model_provenance_hash_changes_when_weights_change(tmp_path):
    ckpt = _fake_checkpoint(tmp_path)
    before = R.model_provenance(ckpt)["safetensors_sha256"]["model.safetensors"]
    (ckpt / "model.safetensors").write_bytes(b"different weights")
    after = R.model_provenance(ckpt)["safetensors_sha256"]["model.safetensors"]
    assert before != after


def test_model_provenance_falls_back_to_the_dir_name_for_step(tmp_path):
    ckpt = _fake_checkpoint(tmp_path, step=17000)
    (ckpt / "trainer_state.json").unlink()
    assert R.model_provenance(ckpt)["global_step"] == 17000


def test_model_provenance_is_empty_for_baselines_only():
    assert R.model_provenance(None) == {}


def test_model_provenance_records_an_error_rather_than_raising(tmp_path):
    prov = R.model_provenance(tmp_path / "does-not-exist")
    assert "error" in prov


def test_manifest_carries_model_provenance(tmp_path):
    prov = {"checkpoint_name": "checkpoint-16000", "global_step": 16000}
    recorder = Rz.EpisodeRecorder(
        tmp_path / "test", ["groot_h"], horizon=8, split="test",
        model_provenance=prov,
    )
    assert recorder.manifest()["model_provenance"] == prov


def test_manifest_provenance_is_empty_dict_without_a_model(tmp_path):
    recorder = Rz.EpisodeRecorder(
        tmp_path / "test", ["copy_last"], horizon=8, split="test",
    )
    assert recorder.manifest()["model_provenance"] == {}


# -- console tee -----------------------------------------------------------


def test_tee_console_duplicates_stdout_to_a_file(tmp_path, capsys):
    with R.tee_console(tmp_path):
        print("a line to both sinks")
    log = (tmp_path / "console.log").read_text()
    assert "a line to both sinks" in log


def test_tee_console_captures_a_traceback_then_reraises(tmp_path):
    with pytest.raises(ValueError):
        with R.tee_console(tmp_path):
            print("before the failure")
            raise ValueError("boom")
    log = (tmp_path / "console.log").read_text()
    assert "before the failure" in log


def test_logging_after_the_tee_closes_does_not_raise(tmp_path):
    """A late log record (torch atexit, shutdown) must degrade, not crash."""
    with R.tee_console(tmp_path):
        logging.basicConfig(level=logging.INFO)
        logging.getLogger("t").info("inside")
    logging.getLogger("t").info("after close")   # must not raise


def test_tee_console_restores_the_original_streams(tmp_path):
    import sys

    before_out, before_err = sys.stdout, sys.stderr
    with R.tee_console(tmp_path):
        assert sys.stdout is not before_out
    assert sys.stdout is before_out
    assert sys.stderr is before_err


# -- environment snapshot --------------------------------------------------


def test_snapshot_environment_writes_the_three_sections(tmp_path):
    out = R.snapshot_environment(tmp_path)
    text = out.read_text()
    assert "## pip freeze" in text
    assert "## nvidia-smi" in text
    assert "## flash-attn" in text
