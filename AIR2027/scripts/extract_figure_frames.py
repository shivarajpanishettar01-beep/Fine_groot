#!/usr/bin/env python
"""Real frames and signals for the schematic figures, taken from the Open-H v2 sample dataset.

    python scripts/extract_figure_frames.py --root /path/to/OpenH-V2_Sample
-> paper/figures/source/*.png and ep0_signals.csv (committed, so the figures build without the dataset)

Dataset: github.com/shivarajpanishettar01-beep/OpenH-V2_Sample (LeRobot v3.0, UR7e + Telemed MPRO-L40S on the
VATA 4-vein phantom, 30 fps). Frames are chosen by their per-frame step description, not by eye:
  ep 0, frame 270  "Keep vein centred in the transverse view." (pilot phase scan_along) -> one lumen (trunk)
  ep 0, frame 604  "Keep both branches of vein in view."                         -> two separate lumens
  ep 2, frame 265  "The probe stays on non bifurcated vein instead of ..."       -> wrong vein
The third-person and wrist-camera frames are ep 0, frame 604 (the same instant as the two-lumen B-mode frame).
Episode 0 of the sample is pilot episode 0 (session S2: same 895 frames, same view window 18.23-22.03 s), so its
frames line up with the pilot labels and scores. Timeline frames: 270 (trunk, one lumen), 604 (both branches),
450 (scan along, near the fork) -> us_ep0_fNNN.png. The trunk frame of fig_task is frame 270 (a single lumen, far from the fork).
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import av
import numpy as np
import pandas as pd
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "paper" / "figures" / "source"

PICKS = [  # (camera, episode, frame, file name, expected step-description prefix)
    ("ultrasound", 0, 270, "us_trunk.png", "Keep vein"),
    ("ultrasound", 0, 604, "us_branches.png", "Keep both branches of vein in view"),
    ("ultrasound", 2, 265, "us_wrong_vein.png", "The probe stays on non bifurcated vein"),
    ("tpv_camera", 0, 604, "tpv_rig.png", "Keep both branches of vein in view"),
    ("wrist_camera", 0, 604, "wrist.png", "Keep both branches of vein in view"),
    ("ultrasound", 0, 270, "us_ep0_f270.png", "Keep vein"),
    ("ultrasound", 0, 604, "us_ep0_f604.png", "Keep both branches of vein in view"),
    ("ultrasound", 0, 450, "us_ep0_f450.png", "Scan along vein toward the trunk"),
    # fig_teaser: sample episode 2 is pilot episode 4 (session S1); middle frame of each phase
    ("ultrasound", 2, 215, "us_ep4_f215.png", "Lower the probe"),
    ("ultrasound", 2, 265, "us_ep4_f265.png", "The probe stays on non bifurcated vein"),
    ("ultrasound", 2, 436, "us_ep4_f436.png", "Follow the branches"),
    ("ultrasound", 2, 569, "us_ep4_f569.png", "Scan along"),
    ("ultrasound", 2, 703, "us_ep4_f703.png", "Keep both branches"),
]


def first(x):
    return x if isinstance(x, str) else x[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    root = ap.parse_args().root
    data = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(root / "data/chunk-000/*.parquet")))])
    data["step"] = data["observation.meta.step_description"].map(first).str.replace(r"\s+", " ", regex=True).str.strip()
    data["phase"] = data["observation.meta.phase"].map(first)
    eps = pd.read_parquet(root / "meta/episodes/chunk-000/file-000.parquet")
    OUT.mkdir(parents=True, exist_ok=True)

    for cam, ep, fi, name, expect in PICKS:
        step = data[(data.episode_index == ep) & (data.frame_index == fi)].step.iloc[0]
        if not step.startswith(expect):
            raise SystemExit(f"{name}: ep {ep} frame {fi} is '{step}', expected '{expect}...'")
        r = eps[eps.episode_index == ep].iloc[0]
        f = root / f"videos/observation.images.{cam}/chunk-000/file-{int(r[f'videos/observation.images.{cam}/file_index']):03d}.mp4"
        k0 = round(float(r[f"videos/observation.images.{cam}/from_timestamp"]) * 30)
        with av.open(str(f)) as c:
            for k, frame in enumerate(c.decode(video=0)):
                if k == k0 + fi:
                    Image.fromarray(frame.to_ndarray(format="rgb24")).save(OUT / name)
                    break
            else:
                raise SystemExit(f"{name}: frame {fi} not found in {f}")
        print("wrote", OUT / name, "|", step)

    g = data[data.episode_index == 0]
    ft = np.stack(g["observation.meta.force_torque"].to_numpy())
    pd.DataFrame({"t": g.timestamp.to_numpy(), "fz": ft[:, 2], "phase": g.phase.to_numpy(),
                  "step": g.step.to_numpy()}).to_csv(OUT / "ep0_signals.csv", index=False)
    print("wrote", OUT / "ep0_signals.csv")


if __name__ == "__main__":
    main()
