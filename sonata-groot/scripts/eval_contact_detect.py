#!/usr/bin/env python3
"""Can the ultrasound image alone tell air from contact? Force supplies the labels.

    python scripts/eval_contact_detect.py \
        --config-dir configs/profiles/v1_visual_last4 \
        --split val --max-episodes 12 --stride 5 \
        --out runs/eval/contact-detect-val

Reads ultrasound frames, scores each with `confidence.coupling_score`, labels
each from the recorded force magnitude, and reports the ROC, the best cut, and
the error rate of the N-frame hysteresis gate.

**Force is used only to LABEL.** The detector being scored sees the image and
nothing else, which is the deployment case: an ultrasound stream, a wrist
camera and poses, with no trusted wrench. See `sonata_groot.contact_detect`.

No GPU: no model is loaded. The cost is video decode.
"""

from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import json
import logging
from pathlib import Path
import sys

import numpy as np

from sonata_groot import confidence as C
from sonata_groot import contact_detect as CD
from sonata_groot import runconfig as R
from sonata_groot.dataset import SonataDataset


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--config-dir", default=None)
    ap.add_argument("--split", default="val")
    ap.add_argument("--stride", type=int, default=5,
                    help="sample every Nth frame; 1 uses every frame")
    ap.add_argument("--max-episodes", type=int, default=12)
    ap.add_argument("--max-frames", type=int, default=6000)
    ap.add_argument("--stream", default="ultrasound",
                    help="which video stream to score")
    ap.add_argument("--consecutive", type=int, nargs="*", default=[1, 3, 5],
                    help="hysteresis widths to report")
    ap.add_argument("--sector-mask", action="store_true",
                    help="derive a temporal-variance sector mask per episode "
                         "and score only inside it. Without this, TUM's static "
                         "overlay saturates every component near 1.0.")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    configs = R.load_all_configs(args.config_dir)
    dataset = SonataDataset(configs["dataset"])
    assert dataset.has_force(), (
        "this dataset has no force channel, so there is nothing to label "
        "against. The method needs a wrench to fit the detector; the detector "
        "itself does not need one at inference."
    )

    from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader

    from sonata_groot.embodiment import register_config
    register_config(configs["embodiment"])
    from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS
    tag = str(configs["embodiment"].tag).lower()
    modality_configs = MODALITY_CONFIGS[tag]

    loader = LeRobotEpisodeLoader(
        dataset_path=dataset.subset_root,
        modality_configs=modality_configs,
        video_backend="torchcodec",
    )
    position = {int(md["episode_index"]): i
                for i, md in enumerate(loader.episodes_metadata)}

    episodes = [e.index for e in dataset.episodes() if e.split == args.split]
    episodes = episodes[: args.max_episodes]
    assert episodes, f"no episodes in split {args.split!r}"
    print(f"{len(episodes)} episodes from split {args.split!r}, stride {args.stride}")

    video_key = next((k for k in modality_configs["video"].modality_keys
                      if args.stream in k), None)
    assert video_key, (
        f"no video key matching {args.stream!r} in "
        f"{list(modality_configs['video'].modality_keys)}"
    )

    # Frames come out through `extract_step_data`, the same decoder the
    # evaluator uses. Reading the loader record's raw keys directly does NOT
    # work -- the record is keyed by full LeRobot feature names and the
    # per-timestep slicing lives in extract_step_data.
    from copy import deepcopy

    from gr00t.data.dataset.sharded_single_step_dataset import extract_step_data

    observation_configs = deepcopy(modality_configs)
    observation_configs.pop("action", None)

    # coupling_score returns FOUR numbers, not one, and they fail differently:
    # `near_field` is the documented contact indicator (the face goes dark
    # first), `echo_fraction` catches an empty image, `mean_confidence` catches
    # shadowing while still coupled, and `score` is near_field * echo_fraction.
    # Which one best separates air from contact is an empirical question, so
    # score all four rather than assuming the product wins.
    FEATURES = ("score", "near_field", "echo_fraction", "mean_confidence")
    per_feature: dict[str, list[CD.LabelledFrame]] = {f: [] for f in FEATURES}

    frames: list[CD.LabelledFrame] = []
    for ep in episodes:
        if len(frames) >= args.max_frames:
            break
        pos = position.get(int(ep))
        if pos is None:
            logging.getLogger(__name__).warning(
                "episode %d not in loader metadata, skipping", ep
            )
            continue
        f_mag, speed = dataset.phase_signals(int(ep))
        record = loader[pos]
        n = len(f_mag)
        scored = 0

        def _frame(idx: int) -> np.ndarray:
            step = extract_step_data(record, int(idx), observation_configs, tag)
            a = np.asarray(step.images[video_key])
            return a[0] if a.ndim == 4 else a

        mask = None
        if args.sector_mask:
            probe_idx = np.linspace(0, n - 1, num=min(12, n), dtype=int)
            mask = CD.variance_sector_mask([_frame(i) for i in probe_idx])
            print(f"  ep {ep}: sector mask keeps {100 * mask.mean():.1f}% of pixels")

        for t in range(0, n, args.stride):
            img = _frame(t)
            cs = C.coupling_score(img, sector_mask=mask)
            for feat in FEATURES:
                per_feature[feat].append(CD.LabelledFrame(
                    episode_index=int(ep), frame=int(t),
                    coupling=float(cs[feat]),
                    force_n=float(f_mag[t]), speed_mm_s=float(speed[t]),
                ))
            frames.append(per_feature["score"][-1])
            scored += 1
            if len(frames) >= args.max_frames:
                break
        n_c = sum(1 for f in frames if f.episode_index == int(ep) and f.in_contact)
        print(f"  ep {ep}: {n} frames, {scored} scored ({n_c} in contact), "
              f"{len(frames)} total", flush=True)

    n_contact = sum(1 for f in frames if f.in_contact)
    print(f"\n{len(frames)} frames scored: {n_contact} in contact, "
          f"{len(frames) - n_contact} in air "
          f"(label: |F| >= {CD.CONTACT_FORCE_N} N)")

    print("\n=== which coupling component separates air from contact? ===")
    print(f"  {'feature':18s} {'AUC':>7} {'oriented':>9} {'ep-rel':>13} "
          f"{'orientation':22s}")
    feature_fits = {}
    for feat in FEATURES:
        ff = CD.fit_threshold(per_feature[feat])
        feature_fits[feat] = ff
        print(f"  {feat:18s} {ff['absolute']['auc']:7.4f} "
              f"{ff['absolute']['auc_oriented']:9.4f} "
              f"{ff['episode_relative']['auc_oriented']:13.4f} "
              f"{ff['absolute']['orientation']:22s}")
    best_feat = max(FEATURES,
                    key=lambda f: feature_fits[f]["absolute"]["auc_oriented"])
    print(f"  -> best: {best_feat}")
    frames = per_feature[best_feat]

    fit = feature_fits[best_feat]
    fit["feature"] = best_feat
    fit["all_features"] = {
        f: {"auc": feature_fits[f]["absolute"]["auc"],
            "auc_episode_relative": feature_fits[f]["episode_relative"]["auc"],
            "separation": feature_fits[f]["absolute"]["separation"],
            "accuracy": feature_fits[f]["absolute"]["best_youden"]["accuracy"]}
        for f in FEATURES
    }
    for name in ("absolute", "episode_relative"):
        r = fit[name]
        b = r["best_youden"]
        print(f"\n=== {name} ===")
        print(f"  AUC                {r['auc']:.4f}")
        print(f"  median in contact  {r['median_coupling_in_contact']:.4f}")
        print(f"  median in air      {r['median_coupling_in_air']:.4f}")
        print(f"  separation         {r['separation']:+.4f}")
        print(f"  best cut           {b['cut']:.4f}  "
              f"TPR {b['tpr']:.3f}  FPR {b['fpr']:.3f}  acc {b['accuracy']:.3f}")
        print(f"  dropped ambiguous  {r['n_ambiguous_dropped']} "
              f"(within {CD.AMBIGUOUS_BAND_N} N of the cut)")

    cut = fit["absolute"]["best_youden"]["cut"]
    higher = fit["absolute"]["orientation"] == "higher_means_contact"
    hyst = []
    rule = fit["absolute"]["best_youden"].get("rule", "coupling >= cut")
    print(f"\n=== hysteresis, rule: {rule.replace('cut', f'{cut:.4f}')} ===")
    print(f"  {'N':>3} {'err':>8} {'flips':>7} {'latency(med)':>13}")
    for k in args.consecutive:
        h = CD.hysteresis_error(frames, cut=cut, consecutive=int(k),
                                higher_means_contact=higher)
        hyst.append(h)
        lat = h["transition_latency_frames"]["median"]
        err = h["error_rate_gated"] if k > 1 else h["error_rate_single_frame"]
        flips = h["state_flips_gated"] if k > 1 else h["state_flips_single_frame"]
        print(f"  {k:>3} {err:>8.4f} {flips:>7} "
              f"{(str(lat) if lat is not None else '-'):>13}")

    print(f"\n  {fit['recommendation']}")

    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "threshold_fit.json").write_text(json.dumps(fit, indent=2) + "\n")
        (out / "hysteresis.json").write_text(json.dumps(hyst, indent=2) + "\n")
        (out / "frames.json").write_text(json.dumps([
            {"episode_index": f.episode_index, "frame": f.frame,
             "coupling": f.coupling, "force_n": f.force_n,
             "speed_mm_s": f.speed_mm_s, "in_contact": f.in_contact}
            for f in frames
        ], indent=2) + "\n")
        R.snapshot_environment(out)
        print(f"\nwrote {out}/threshold_fit.json, hysteresis.json, frames.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
