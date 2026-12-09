#!/usr/bin/env python3
"""rss27 RUN4 Run 1: GR00T-H image-token features (phi) on the labelled bifurcated-vein frames.

    python scripts/export_view_features.py --config-dir configs/profiles/prelim_bif_B1_s42 \
        --model runs/prelim_bif_B1_s42/checkpoint-10000 [--base-backbone <GR00T-H-N1.7 snapshot dir>] \
        --labelled <labelled LeRobot dataset dir> --frames <frame_list.npz> --out <features.npz>

phi = output of the VLM backbone (`Qwen3Backbone.forward` -> backbone_features, its last kept hidden layer; the
tensor the action expert reads), mean over the image tokens (`image_mask`), captured with a forward hook. The hook
stops the forward pass right after the backbone, so the action head never runs and the state input does not matter
(the backbone sees only images and language). Same definition as scripts/export_pilot_embeddings.py (rss27 D3).

Images: the labelled dataset's own ultrasound and wrist-camera frames (decoded RGB with PyAV), resized with bilinear
interpolation to the frame size of the training dataset's videos for that camera, then passed through the
checkpoint's own processor exactly like a training/eval frame. Language: the B1 training sentence of a vein-2
training episode (read from the training dataset, not typed here). Every other observation key is taken from that
same training frame.

--base-backbone: load the backbone weights of the base GR00T-H checkpoint (before our fine-tuning) over the
fine-tuned model, so the preprocessing pipeline is identical and only the backbone weights change. Prints how many
backbone tensors differ from the fine-tuned ones.

Output npz: emb_all (n, d) mean over all image tokens; emb_cam<i> (n, d) mean over camera i's tokens (cameras in the
model's video-key order, tokens split in equal contiguous blocks; written only if that split is exact); episode,
frame_index, and settings.
"""

from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import json
from copy import deepcopy
from pathlib import Path

import numpy as np

from sonata_groot import evaluate as E
from sonata_groot import runconfig as R
from sonata_groot.dataset import SonataDataset


class _Stop(Exception):
    pass


def decode_rgb(path: Path, wanted: set[int]) -> dict[int, np.ndarray]:
    import av

    out: dict[int, np.ndarray] = {}
    with av.open(str(path)) as c:
        for i, f in enumerate(c.decode(video=0)):
            if i in wanted:
                out[i] = f.to_ndarray(format="rgb24")
            if len(out) == len(wanted):
                break
    missing = wanted - set(out)
    assert not missing, f"{path}: frames {sorted(missing)[:5]} not decoded"
    return out


def resize(img: np.ndarray, hw: tuple[int, int]) -> np.ndarray:
    import torch
    import torch.nn.functional as F

    if img.shape[:2] == hw:
        return img
    t = torch.from_numpy(img).permute(2, 0, 1)[None].float()
    t = F.interpolate(t, size=hw, mode="bilinear", align_corners=False)
    return t[0].permute(1, 2, 0).round().clamp(0, 255).byte().numpy()


def load_base_backbone(model, snap: Path) -> dict[str, int]:  # type: ignore[no-untyped-def]
    import torch
    from safetensors.torch import load_file

    idx = json.loads((snap / "model.safetensors.index.json").read_text())["weight_map"]
    own = model.state_dict()
    keys = [k for k in idx if k.startswith("backbone.") and k in own]
    skipped = [k for k in idx if k.startswith("backbone.") and k not in own]
    sd: dict[str, torch.Tensor] = {}
    for shard in sorted({idx[k] for k in keys}):
        part = load_file(str(snap / shard))
        sd.update({k: v for k, v in part.items() if k in keys})
    changed = sum(int(not torch.equal(own[k].cpu(), sd[k].to(own[k].dtype))) for k in keys)
    res = model.load_state_dict(sd, strict=False)
    assert not res.unexpected_keys, res.unexpected_keys[:5]
    return {"loaded": len(keys), "differ_from_finetuned": changed, "skipped_not_in_model": len(skipped)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config-dir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-backbone", type=Path, default=None)
    ap.add_argument("--labelled", type=Path, required=True)
    ap.add_argument("--frames", type=Path, required=True)
    ap.add_argument("--template-session", default="vein_2/session_20261124")
    ap.add_argument("--max-gpu-frac", type=float, default=0.2)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--language", default=None,
                    help="prompt the backbone sees (default: the template training episode's sentence). "
                         "Measured 2026-12-07: phi is identical (cosine 1.0) under a branch-A prompt and a "
                         "neutral one -- the image tokens precede the text and attention is causal -- so "
                         "this only changes the recorded setting, not the features.")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    import torch
    from gr00t.data.dataset.sharded_single_step_dataset import extract_step_data

    torch.cuda.set_per_process_memory_fraction(a.max_gpu_frac, 0)
    fl = np.load(a.frames)
    ep, fi = fl["episode"].astype(int), fl["frame_index"].astype(int)
    if a.limit:
        ep, fi = ep[: a.limit], fi[: a.limit]

    configs = R.load_all_configs(a.config_dir)
    ds = SonataDataset(configs["dataset"])
    meta = [json.loads(x) for x in open(ds.subset_root / "meta" / "episodes.jsonl")]
    tmpl = next(m for m in meta if m["split"] == "train" and m["source_bag"].startswith(a.template_session + "/"))
    pred = E.GrootPredictor(ds, a.model, configs["embodiment"], device="cuda:0", name="policy", seed=0)
    base_info = load_base_backbone(pred.policy.model, a.base_backbone) if a.base_backbone else None
    if base_info:
        print("base backbone:", base_info, flush=True)
    pred.policy.model.eval()

    ocfg = deepcopy(pred.modality_configs)
    ocfg.pop("action", None)
    step = extract_step_data(pred._episode_frame(int(tmpl["episode_index"])), 0, ocfg, pred.policy.embodiment_tag)
    cams = list(pred.modality_configs["video"].modality_keys)
    text = a.language if a.language is not None else step.text
    hw = {k: tuple(np.asarray(step.images[k]).shape[-3:-1]) for k in cams}
    src_key = {k: f"observation.images.{k}" for k in cams}
    for k in cams:
        assert (a.labelled / "videos" / src_key[k]).is_dir(), f"labelled set has no {src_key[k]}"
    print(f"cameras {cams}, training frame size {hw}, language {text!r}", flush=True)
    base_obs = {"state": {k: np.asarray(v, np.float32)[None, :] for k, v in step.states.items()},
                "language": {k: [[text]] for k in pred.modality_configs["language"].modality_keys}}

    cap: dict[str, np.ndarray] = {}

    def hook(_m, _i, out):  # type: ignore[no-untyped-def]
        f, m = out["backbone_features"][0].float(), out["image_mask"][0]
        tok = f[m]
        cap["all"] = tok.mean(0).cpu().numpy()
        n = tok.shape[0]
        cap["split_ok"] = np.array(n % len(cams) == 0)
        if n % len(cams) == 0:
            for i, blk in enumerate(tok.split(n // len(cams))):
                cap[f"cam{i}"] = blk.mean(0).cpu().numpy()
        cap["n_tok"] = np.array(n)
        raise _Stop

    h = pred.policy.model.backbone.register_forward_hook(hook)
    rows: dict[str, list[np.ndarray]] = {"all": [], **{f"cam{i}": [] for i in range(len(cams))}}
    ntok = []
    done = 0
    for e in sorted(set(ep)):
        sel = np.flatnonzero(ep == e)
        imgs = {k: decode_rgb(a.labelled / "videos" / src_key[k] / "chunk-000" / f"file-{e:03d}.mp4",
                              set(fi[sel].tolist())) for k in cams}
        for j in sel:
            obs = dict(base_obs)
            obs["video"] = {k: resize(imgs[k][fi[j]], hw[k])[None, None] for k in cams}
            try:
                with torch.no_grad():
                    pred.policy.get_action(obs)
            except _Stop:
                pass
            else:
                raise RuntimeError("backbone hook did not fire")
            rows["all"].append(cap["all"])
            for i in range(len(cams)):
                rows[f"cam{i}"].append(cap.get(f"cam{i}", np.full_like(cap["all"], np.nan)))
            ntok.append(int(cap["n_tok"]))
            done += 1
            if done % 250 == 0 or done == len(ep):
                print(f"  {done}/{len(ep)}", flush=True)
    h.remove()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, episode=ep, frame_index=fi, n_image_tokens=np.asarray(ntok),
             cameras=np.array(cams), **{f"emb_{k}": np.asarray(v, np.float32) for k, v in rows.items()},
             settings=np.array(json.dumps({
                 "model": a.model, "base_backbone": str(a.base_backbone) if a.base_backbone else None,
                 "base_info": base_info, "layer": "Qwen3Backbone output (backbone_features), last kept hidden layer",
                 "pooling": "mean over image tokens (image_mask); per camera = equal contiguous token blocks",
                 "images": f"labelled RGB frames resized bilinear to training video size {hw}, then the checkpoint's processor",
                 "language": text, "cameras": cams})))
    print(json.dumps({"out": str(a.out), "n": len(ep), "dim": int(np.asarray(rows['all']).shape[1]),
                      "n_image_tokens": sorted(set(ntok))}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
