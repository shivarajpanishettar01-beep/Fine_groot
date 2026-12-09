"""Experiment registry and validation-only model selection. Pure logic.

Builds tiny fake run directories (a <split>.json plus a runconfig.json) and
checks metric read-back, the horizon probes, registry round-trip, and -- the
important one -- that selection refuses to use the test split.
"""

from __future__ import annotations

import json

from sonata_groot import experiments as X


def _write_run(run_dir, split, trans_mae, per_step_trans, *, model="groot_h"):
    run_dir.mkdir(parents=True, exist_ok=True)
    steps = list(range(1, len(per_step_trans) + 1))
    data = {
        "n_samples": 100, "n_episodes": 10,
        "methods": {
            "zero_delta": {"overall": {"n": 100, "trans_mae_mm": 30.0,
                "trans_rmse_mm": 40.0, "rot_mae_deg": 8.0,
                "endpoint_drift_mm": 50.0, "sign_agreement": 0.0}},
            model: {
                "overall": {"n": 100, "trans_mae_mm": trans_mae,
                    "trans_rmse_mm": trans_mae * 2, "rot_mae_deg": 3.0,
                    "endpoint_drift_mm": trans_mae * 1.5, "sign_agreement": 0.8},
                "per_step": {"step": steps, "trans_mae_mm": list(per_step_trans)},
            },
        },
    }
    (run_dir / f"{split}.json").write_text(json.dumps(data))
    (run_dir / "runconfig.json").write_text(json.dumps({
        "sonata_groot_commit": "abc", "gr00t_h_commit": "def",
        "base_model": "nvidia/GR00T-H-N1.7", "horizon": len(steps),
        "streams": ["tpv_camera"], "state_dropout_prob": 1.0,
    }))


def test_read_run_metrics_and_probes(tmp_path):
    per_step = [float(i) for i in range(1, 51)]
    _write_run(tmp_path / "r", "test", 12.0, per_step)
    m = X.read_run_metrics(tmp_path / "r", "test")
    assert m["trans_mae_mm"] == 12.0
    assert m["method"] == "groot_h"
    assert m["horizon_probes"]["t+1"] == 1.0
    assert m["horizon_probes"]["t+50"] == 50.0


def test_provenance_readback(tmp_path):
    _write_run(tmp_path / "r", "test", 12.0, [1.0] * 50)
    prov = X.read_run_provenance(tmp_path / "r")
    assert prov["gr00t_h_commit"] == "def"
    assert prov["base_model"].endswith("N1.7")


def test_registry_round_trip(tmp_path):
    entries = [
        X.ExperimentEntry(name="baseline", kind="baseline", status="executed",
                          role="baseline", run_dir="runs/x"),
        X.ExperimentEntry(name="plan_a", kind="train", status="NOT_EXECUTED",
                          description="planned", command="run it"),
    ]
    path = tmp_path / "registry.json"
    X.save_registry(entries, path)
    back = X.load_registry(path)
    assert [e.name for e in back] == ["baseline", "plan_a"]
    assert back[1].status == "NOT_EXECUTED"


def test_selection_refuses_test_only(tmp_path):
    """A candidate evaluated only on test must not be selected -- that is the leak."""
    run = tmp_path / "cand"
    _write_run(run, "test", 9.0, [1.0] * 50)
    entries = [X.ExperimentEntry(name="cand", kind="train", status="executed",
                                 role="candidate", run_dir=str(run))]
    result = X.select_best(entries, split="val")
    assert result["selected"] is None
    assert "test" in result["reason"].lower()


def test_selection_picks_lowest_val_trans_mae(tmp_path):
    for name, tm in (("a", 12.0), ("b", 8.5), ("c", 10.0)):
        run = tmp_path / name
        _write_run(run, "val", tm, [1.0] * 50)
    entries = [
        X.ExperimentEntry(name=n, kind="train", status="executed",
                          role="candidate", run_dir=str(tmp_path / n))
        for n in ("a", "b", "c")
    ]
    result = X.select_best(entries, split="val")
    assert result["selected"] == "b"
    assert result["trans_mae_mm"] == 8.5


def test_read_run_metrics_finds_the_nested_layout(tmp_path):
    """run_eval.py writes <out>/<model_name>/<split>.json, not <out>/<split>.json.

    Reading only the flat path made every nested evaluation look unevaluated:
    package_checkpoint shipped an empty eval_metrics and select_best refused to
    choose, both silently.
    """
    import json as _json
    from sonata_groot import experiments as X

    run = tmp_path / "eval-run"
    (run / "groot_h_ckpt").mkdir(parents=True)
    (run / "groot_h_ckpt" / "val.json").write_text(_json.dumps({
        "methods": {
            "copy_last": {"overall": {"trans_mae_mm": 1.0, "trans_rmse_mm": 1.1, "rot_mae_deg": 0.1, "endpoint_drift_mm": 2.0, "sign_agreement": 0.9}},
            "groot_h_ckpt": {"overall": {"trans_mae_mm": 0.5, "trans_rmse_mm": 0.6, "rot_mae_deg": 0.1, "endpoint_drift_mm": 1.0, "sign_agreement": 0.9},
                             "per_step": {"step": [1], "trans_mae_mm": [0.1]}},
        }}))
    m = X.read_run_metrics(run, "val")
    assert m and m["trans_mae_mm"] == 0.5


def test_read_run_metrics_still_reads_the_flat_layout(tmp_path):
    import json as _json
    from sonata_groot import experiments as X

    run = tmp_path / "flat"; run.mkdir()
    (run / "test.json").write_text(_json.dumps({
        "methods": {"copy_last": {"overall": {"trans_mae_mm": 2.0, "trans_rmse_mm": 2.1, "rot_mae_deg": 0.1, "endpoint_drift_mm": 3.0, "sign_agreement": 0.9}},
                    "m": {"overall": {"trans_mae_mm": 1.5, "trans_rmse_mm": 1.6, "rot_mae_deg": 0.1, "endpoint_drift_mm": 2.5, "sign_agreement": 0.9}, "per_step": {}}}}))
    assert X.read_run_metrics(run, "test")["trans_mae_mm"] == 1.5


def test_ambiguous_nested_models_are_rejected(tmp_path):
    import json as _json
    import pytest as _pytest
    from sonata_groot import experiments as X

    run = tmp_path / "two"
    for name in ("a", "b"):
        (run / name).mkdir(parents=True)
        (run / name / "val.json").write_text(_json.dumps({
            "methods": {"copy_last": {"overall": {"trans_mae_mm": 1.0, "trans_rmse_mm": 1.1, "rot_mae_deg": 0.1, "endpoint_drift_mm": 2.0, "sign_agreement": 0.9}},
                        name: {"overall": {"trans_mae_mm": 0.5, "trans_rmse_mm": 0.6, "rot_mae_deg": 0.1, "endpoint_drift_mm": 1.0, "sign_agreement": 0.9}, "per_step": {}}}}))
    with _pytest.raises(AssertionError, match="ambiguous"):
        X.read_run_metrics(run, "val")
