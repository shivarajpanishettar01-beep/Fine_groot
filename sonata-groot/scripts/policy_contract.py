#!/usr/bin/env python
"""Load a checkpoint standalone: print what it expects, and time it.

Run this on the workstation before wiring anything to a robot. It loads the
checkpoint the way Project 2 will, prints the observation contract read from the
checkpoint's own registered modality config, and (with --benchmark) measures
inference latency on synthetic observations so you know whether it fits your
control cycle.

    python scripts/policy_contract.py \
        --model checkpoints/best/<name> \
        --embodiment-config configs/embodiment_rig.yaml

    python scripts/policy_contract.py --model ... --embodiment-config ... \
        --benchmark 20 --denoising-steps 4

Needs the GPU stack. Nothing here touches a dataset.
"""

from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import json
import logging
import sys

import numpy as np

from sonata_groot.policy import GrootHPolicy, Observation


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="checkpoint directory")
    ap.add_argument("--embodiment-config", required=True)
    ap.add_argument("--dataset-config", default=None,
                    help="the dataset.yaml the checkpoint was TRAINED under. "
                         "Supplies pose_unit_scale, which is what makes the "
                         "printed chunk metres. Omit only for a checkpoint you "
                         "know is metric-native (TUM, rig); an HKBU-trained one "
                         "without it reports and returns millimetres.")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--denoising-steps", type=int, default=None)
    ap.add_argument("--benchmark", type=int, default=0,
                    help="run N synthetic inferences and report latency")
    ap.add_argument("--image-hw", default="480,640", help="synthetic frame size")
    ap.add_argument("--instruction",
                    default="Scan the vascular phantom with the ultrasound probe.")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    policy = GrootHPolicy.from_configs(
        args.model, args.embodiment_config,
        dataset_config=args.dataset_config,
        device=args.device, denoising_steps=args.denoising_steps,
    )
    contract = policy.contract()
    print(json.dumps(contract, indent=2))

    if not args.benchmark:
        print("\nPass --benchmark N to time it against your control cycle.")
        return 0

    h, w = (int(x) for x in args.image_hw.split(","))
    rng = np.random.default_rng(0)
    # Synthetic but contract-shaped: exercises the real code path, and the
    # numbers are meaningless as *predictions* -- this measures speed only.
    widths = {"eef_pose": 7, "force_torque": 6, "pose_delta": 6, "joint_angles": 7}
    state = {k: np.zeros(widths.get(k, 6)) for k in policy.state_keys}
    # A 7-wide pose is xyz + quaternion, and REL_XYZ_ROT6D uses it as the
    # reference rotation when converting the chunk back to absolute. All-zeros
    # is not a rotation -- scipy raises "zero norm quaternions" from inside
    # unapply_action -- so give it a unit one. Which component carries the 1
    # does not matter here: this measures latency, and the predictions are
    # meaningless by construction.
    for key, vec in state.items():
        if vec.size == 7:
            vec[3:] = (1.0, 0.0, 0.0, 0.0)
    obs = Observation(
        images={k: rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
                for k in policy.video_keys},
        state=state,
        instruction=args.instruction,
    )
    for i in range(int(args.benchmark)):
        action = policy.predict(obs)
        if i == 0:
            print(f"\nfirst action chunk: shape {action.shape} "
                  f"(absolute xyz+Euler, metres/radians)")

    lat = policy.latency_summary()
    print("\nlatency (model forward only):")
    print(json.dumps(lat, indent=2))
    if lat.get("p95_ms"):
        hz = 1000.0 / lat["p95_ms"]
        print(f"\nsustainable at ~{hz:.1f} Hz at p95 "
              f"(a 20 Hz loop needs p95 < 50 ms). Observation assembly, video "
              f"decode and the robot round-trip are NOT included.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
