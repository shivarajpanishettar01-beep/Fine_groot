"""HKBU consolidation + the ultrasound-only loader path.

Builds a tiny synthetic HKBU-shaped source (two CT cases, quat poses in mm,
per-episode video files) and checks: split-by-case (no case in two splits),
instruction canonicalisation (offset suffix stripped), parquet re-indexing, and
that the consolidated dataset loads through SonataDataset with mm->m scaling and
no force channel, producing an exact-zero oracle.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

pytest.importorskip("pandas", reason="needs parquet")
pytest.importorskip("pyarrow", reason="needs parquet")

import pyarrow as pa
import pyarrow.parquet as pq

from sonata_groot import baselines as B
from sonata_groot import evaluate as E
from sonata_groot import hkbu as H
from sonata_groot.dataset import DatasetConfig, SonataDataset


def _write_case(root, case, n_eps, rng, *, with_offset=False):
    """A minimal HKBU-shaped per-case dataset under root/case."""
    d = root / case
    (d / "meta").mkdir(parents=True)
    (d / "data" / "chunk-000").mkdir(parents=True)
    eps = []
    for e in range(n_eps):
        n = 40 + e
        # Absolute pose trajectory in mm, quat identity-ish.
        xyz = 100.0 + np.cumsum(rng.normal(0, 2.0, (n, 3)), axis=0)  # mm
        quat = np.tile([0.0, 0.0, 0.0, 1.0], (n, 1))
        state = np.concatenate([xyz, quat], axis=1)
        action = np.roll(state, -1, axis=0)          # action[t] = state[t+1]
        tab = pa.table({
            "episode_index": pa.array([e] * n, pa.int32()),
            "frame_index": pa.array(list(range(n)), pa.int32()),
            "timestamp": pa.array([i / 20.0 for i in range(n)], pa.float64()),
            "task_index": pa.array([0] * n, pa.int32()),
            "observation.state": pa.array([r.tolist() for r in state]),
            "action": pa.array([r.tolist() for r in action]),
        })
        pq.write_table(tab, d / "data" / "chunk-000" / f"episode_{e:06d}.parquet")
        vdir = d / "videos" / f"episode_{e:06d}"
        vdir.mkdir(parents=True)
        (vdir / f"{H.VIDEO_KEY}.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42")  # dummy
        instr = "Navigate from P1 to P2"
        if with_offset and e % 2:
            instr += " (offset 0)"
        eps.append({"episode_index": e, "tasks": [instr], "length": n,
                    "segment": 1, "is_offset": bool(with_offset and e % 2)})
    (d / "meta" / "episodes.jsonl").write_text(
        "\n".join(json.dumps(r) for r in eps) + "\n")
    (d / "meta" / "tasks.jsonl").write_text(
        json.dumps({"task_index": 0, "task": "Liver standard plane scanning"}) + "\n")
    info = {"codebase_version": "v2.1", "fps": 20, "total_episodes": n_eps,
            "chunks_size": 1000,
            "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
            "video_path": "videos/episode_{episode_index:06d}/{video_key}.mp4",
            "features": {
                "action": {"dtype": "float32", "shape": [7],
                           "names": ["x", "y", "z", "qx", "qy", "qz", "qw"]},
                "observation.state": {"dtype": "float32", "shape": [7],
                    "names": ["x", "y", "z", "qx", "qy", "qz", "qw"]},
                "observation.images.ultrasound": {"dtype": "video",
                    "shape": [512, 512, 3], "names": ["height", "width", "channels"]},
            }}
    (d / "meta" / "info.json").write_text(json.dumps(info))


@pytest.fixture
def hkbu_src(tmp_path, rng):
    src = tmp_path / "ultravision_lab"
    _write_case(src, "caseA", 6, rng, with_offset=True)
    _write_case(src, "caseB", 5, rng)
    return src


def test_assign_case_splits_is_case_level():
    split = H.assign_case_splits([f"c{i}" for i in range(10)])
    assert set(split.values()) <= {"train", "val", "test"}
    # every case gets exactly one split
    assert len(split) == 10


def test_consolidate_counts_and_split_by_case(hkbu_src, tmp_path):
    out = tmp_path / "hkbu_all"
    rep = H.consolidate(hkbu_src, out)
    assert rep.episodes == 11 and rep.cases == 2
    # With 2 cases: one train, one test; the two cases must not share a split.
    man = json.loads((out / "meta" / "case_manifest.json").read_text())
    splits = {c: man[c]["split"] for c in man}
    assert splits["caseA"] != splits["caseB"]
    # Split ranges are contiguous and cover every episode exactly once.
    eps = json.loads
    ranges = json.loads((out / "meta" / "info.json").read_text())["splits"]
    covered = []
    for r in ranges.values():
        a, b = map(int, r.split(":"))
        covered += list(range(a, b))
    assert sorted(covered) == list(range(11))


def test_offset_suffix_canonicalised(hkbu_src, tmp_path):
    out = tmp_path / "hkbu_all"
    H.consolidate(hkbu_src, out)
    tasks = [json.loads(l)["task"]
             for l in (out / "meta" / "tasks.jsonl").read_text().splitlines()]
    # caseA had "(offset 0)" variants; they must collapse to the base instruction.
    assert "Navigate from P1 to P2" in tasks
    assert not any("offset" in t for t in tasks)


def test_parquet_reindexed_to_global(hkbu_src, tmp_path):
    out = tmp_path / "hkbu_all"
    H.consolidate(hkbu_src, out)
    # episode 7 (global) must carry episode_index==7 inside the parquet.
    p = out / "data" / "chunk-000" / "episode_000007.parquet"
    ei = pq.read_table(p, columns=["episode_index"]).column("episode_index").to_pylist()
    assert set(ei) == {7}


def test_hkbu_modality_json_maps_state_to_observation_state(hkbu_src, tmp_path):
    from sonata_groot import modality as Mo
    out = tmp_path / "hkbu_all"
    H.consolidate(hkbu_src, out)
    Mo.write_modality_json(out, streams=["ultrasound"],
                           state_groups=Mo.HKBU_STATE_GROUPS,
                           action_groups=Mo.HKBU_ACTION_GROUPS, overwrite=True)
    res = Mo.verify_modality_json(out)["resolved"]
    assert res["state.eef_pose"] == "observation.state[0:7]"   # genuine pose, no leak
    assert res["action.eef_pose"] == "action[0:7]"             # quat, 7-wide
    assert res["video.ultrasound"] == "observation.images.ultrasound"


def test_embodiment_hkbu_config_parses():
    from pathlib import Path
    from sonata_groot import embodiment as Emb
    cfg = Emb.load_embodiment_config(
        Path(__file__).resolve().parents[1] / "configs" / "embodiment_hkbu.yaml"
    )
    assert cfg.rotation_format == "quat"
    # pose_delta is embedded but zeroed by state_dropout_prob 1.0. It must NOT
    # be empty: an empty state group reaches torch.cat([]) in the processor and
    # kills training inside a DataLoader worker (seen 2026-09-11). vision_only
    # is asserted below and is what makes this run state-free.
    assert cfg.proprioceptive_state_keys == ["pose_delta"]
    assert cfg.state_keys_when_not_masked == []
    assert cfg.state_dropout_prob == 1.0
    assert cfg.streams == ["ultrasound"]
    assert cfg.vision_only is True
    assert cfg.action_horizon == 16


def test_embodiment_rejects_empty_state_group(tmp_path):
    """An embodiment that embeds nothing must fail at config load, not hours in.

    An empty state group reaches `torch.cat([])` inside a DataLoader worker
    (processing_gr00t_n1d7.py), which surfaces minutes into a multi-hour run
    with a message that names neither the config nor the key.
    """
    import pytest
    from pathlib import Path
    from sonata_groot import embodiment as Emb

    src = (Path(__file__).resolve().parents[1] / "configs" / "embodiment_hkbu.yaml").read_text()
    bad = src.replace("proprioceptive_state_keys:\n  - pose_delta",
                      "proprioceptive_state_keys: []")
    assert bad != src, "embodiment_hkbu.yaml changed shape -- update this test"
    path = tmp_path / "empty_state.yaml"
    path.write_text(bad)

    with pytest.raises(AssertionError, match="embeds no state keys"):
        Emb.load_embodiment_config(path)


def test_consolidated_loads_ultrasound_only_with_scale(hkbu_src, tmp_path):
    out = tmp_path / "hkbu_all"
    H.consolidate(hkbu_src, out)
    cfg = DatasetConfig(
        root=str(tmp_path), subset="hkbu_all", streams=["ultrasound"],
        phantom_values=[], pose_source_column="observation.state",
        pose_unit_scale=0.001, horizon=10, eval_stride=3,
    )
    ds = SonataDataset(cfg)
    assert ds.has_force() is False
    assert len(ds.episodes()) == 11
    # mm -> m: source poses were ~100 mm, so metres should be ~0.1.
    p = ds.absolute_pose(ds.episodes()[0].index)
    assert 0.05 < abs(p[0, 0]) < 0.5
    res = E.run_evaluation(ds, B.build_baselines(cfg.horizon), split="test",
                           max_episodes=5)
    assert res.accumulators["oracle"].overall.summary()["trans_mae_mm"] == 0.0
    assert res.phases_present()  # speed-only phases exist


def test_image_history_drives_video_delta_indices():
    """T frames must become delta_indices [-(T-1) .. 0], ending at the current frame."""
    import dataclasses
    from pathlib import Path
    from sonata_groot import embodiment as Emb

    Emb.import_open_h()
    cfg = Emb.load_embodiment_config(
        Path(__file__).resolve().parents[1] / "configs" / "embodiment_hkbu.yaml"
    )
    assert cfg.image_history == 1, "default must stay 1 -- every pre-2026-09-11 run used it"
    assert Emb.build_modality_config(cfg)["video"].delta_indices == [0]

    for t, expected in [(2, [-1, 0]), (4, [-3, -2, -1, 0])]:
        mc = Emb.build_modality_config(dataclasses.replace(cfg, image_history=t))
        assert mc["video"].delta_indices == expected
        # The current frame must always be the last one the model sees.
        assert mc["video"].delta_indices[-1] == 0


def test_hist4_configs_request_four_frames():
    from pathlib import Path
    from sonata_groot import embodiment as Emb

    Emb.import_open_h()
    root = Path(__file__).resolve().parents[1] / "configs"
    for name in ("embodiment_hkbu_hist4.yaml", "embodiment_tum_usonly_hist4.yaml"):
        cfg = Emb.load_embodiment_config(root / name)
        assert cfg.image_history == 4, name
        assert Emb.build_modality_config(cfg)["video"].delta_indices == [-3, -2, -1, 0], name
        # Still vision-only: history is not a back door for proprioception.
        assert cfg.vision_only is True, name
        assert cfg.streams == ["ultrasound"], name


def test_hist4_spec_enables_padding_and_unfreezes_vision():
    """The spec must carry allow_padding, or training dies on wrapped frames."""
    import yaml
    from pathlib import Path

    spec = yaml.safe_load(
        (Path(__file__).resolve().parents[1] / "configs"
         / "cotrain_tum_hkbu_hist4_tunevisual.yaml").read_text()
    )
    ov = spec["train_overrides"]
    assert ov["allow_padding"] is True, "image_history 4 without padding trains on wrong frames"
    assert ov["tune_visual"] is True
    # Effective batch must match the baseline so the comparison stays like-for-like.
    assert ov["global_batch_size"] * ov["gradient_accumulation_steps"] == 32
    # 24k by measurement, not 40k -- see the spec's own comment block.
    assert ov["max_steps"] == 24000
    assert ov["save_total_limit"] >= 6, "tail checkpoints must survive to verify convergence"


def test_train_config_passes_allow_padding_through():
    """allow_padding must reach data config; default off so old runs are unchanged."""
    from pathlib import Path
    from sonata_groot import train as T
    from sonata_groot import embodiment as Emb

    Emb.import_open_h()
    root = Path(__file__).resolve().parents[1]
    cfg = Emb.load_embodiment_config(root / "configs" / "embodiment_hkbu_hist4.yaml")

    off = T.build_train_config("/tmp/ds", cfg, {})
    assert off["data"]["allow_padding"] is False, "default must stay off"

    on = T.build_train_config("/tmp/ds", cfg, {"allow_padding": True, "tune_visual": True})
    assert on["data"]["allow_padding"] is True
    assert on["model"]["tune_visual"] is True
    assert on["model"]["tune_llm"] is False, "language backbone stays frozen"
