#!/usr/bin/env python3
"""
download_openh.py — fetch Open-H ultrasound subsets to local disk.

Run this on the WORKSTATION, not the laptop.

The Open-H repository bundles many independent LeRobot datasets. Rather than
hardcoding paths (which drift between releases), this script discovers every
ultrasound subset by locating its meta/info.json, then downloads only the ones
named in ENABLED.

    # see what exists without downloading anything
    python download_openh.py --list

    # download the enabled subsets
    python download_openh.py --out /data/openh

    # metadata only, no video (fast, a few MB, good for schema work)
    python download_openh.py --out /data/openh --meta-only

Requires HF_TOKEN in the environment. The repository may be gated -- accept the
terms on the dataset page first or every request returns 401.
"""

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ID = "nvidia/PhysicalAI-Robotics-Open-H-Embodiment"
REPO_TYPE = "dataset"

# --------------------------------------------------------------------------
# Which subsets to download.
#
# Only TUM SonATA is active. The others are the ultrasound subsets seen during
# the survey -- uncomment as they become needed. Paths are matched as
# substrings against the discovered roots, so a partial path is fine.
#
# NOTE: this list is indicative, not exhaustive. Run --list to see what the
# repository actually contains before relying on any entry.
# --------------------------------------------------------------------------

ENABLED = [
    # TUM CAMP SonATA -- arm, thyroid, abdomen phantoms; linear + curved probes;
    # synchronized force; 5 language fields. The primary dataset for this project.
    "tum/computer_aided_medical_procedures_camp_lab/sonata_all",

    # ---- CUHK -----------------------------------------------------------
    # Probe placement. Closest analogue to imaging-only vascular access.
    # "cuhk/bernard_cheng/us_ppnr/probe_placement",

    # Needle retrieval. Relevant only if the task grows to include insertion.
    # "cuhk/bernard_cheng/us_ppnr/needle_retrieval",

    # Vessel insertion. Direct anatomical match; check probe geometry first.
    # "cuhk/xiangyu_chu/bmt_insertion_vessel_dataset",

    # Tracked ultrasound.
    # "cuhk/hongliang_ren/tracked_us",

    # ---- Balgrist -------------------------------------------------------
    # SonoGym. SIMULATION, not real capture: synthetic linear probe, constant
    # 179-frame episodes, zero timestamp jitter, one repeated instruction
    # across 1024 episodes. Useful as a schema example and possibly as a
    # closed-loop environment. Useless as a capture-format reference.
    # "balgrist/sonogym_open_h_us_guidance",

    # ---- Everything else ------------------------------------------------
    # Run --list and paste additional roots here as needed.
]

# Files pulled for every enabled subset. Video is by far the largest component.
META_PATTERNS = ["{root}/meta/*", "{root}/README.md"]
DATA_PATTERNS = ["{root}/data/**"]
VIDEO_PATTERNS = ["{root}/videos/**"]


def discover(api):
    """Every LeRobot dataset root under Ultrasound/, found via meta/info.json."""
    files = api.list_repo_files(REPO_ID, repo_type=REPO_TYPE)
    roots = sorted({
        f[: -len("meta/info.json")].rstrip("/")
        for f in files if f.endswith("meta/info.json")
    })
    return files, [r for r in roots if r.lower().startswith("ultrasound/")]


def match_enabled(roots, enabled):
    """Substring match so partial paths in ENABLED work."""
    sel, missed = [], []
    for want in enabled:
        hits = [r for r in roots if want in r]
        if hits:
            sel.extend(hits)
        else:
            missed.append(want)
    return sorted(set(sel)), missed


def size_report(files, roots):
    """File counts per root -- a proxy for download size before committing."""
    out = []
    for r in roots:
        sub = [f for f in files if f.startswith(r + "/")]
        out.append({
            "root": r,
            "files": len(sub),
            "parquet": sum(1 for f in sub if f.endswith(".parquet")),
            "mp4": sum(1 for f in sub if f.endswith(".mp4")),
        })
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="./openh", help="local download root")
    ap.add_argument("--list", action="store_true",
                    help="show every ultrasound subset and exit")
    ap.add_argument("--meta-only", action="store_true",
                    help="metadata and README only, no parquet or video")
    ap.add_argument("--no-video", action="store_true",
                    help="parquet and metadata, skip the mp4 files")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    token = os.environ.get("HF_TOKEN")
    if not token:
        print("warning: HF_TOKEN not set -- gated repositories will return 401",
              file=sys.stderr)

    try:
        from huggingface_hub import HfApi, snapshot_download
    except ImportError:
        sys.exit("pip install huggingface_hub")

    api = HfApi(token=token)
    print(f"listing {REPO_ID} ...")
    files, roots = discover(api)
    print(f"{len(files)} files, {len(roots)} ultrasound subsets\n")

    if args.list:
        for row in size_report(files, roots):
            print(f"  {row['root']}")
            print(f"      {row['files']:6d} files  "
                  f"{row['parquet']:5d} parquet  {row['mp4']:5d} mp4")
        print("\nAdd any of these to ENABLED at the top of this script.")
        return

    selected, missed = match_enabled(roots, ENABLED)
    for m in missed:
        print(f"warning: nothing in the repository matches '{m}'", file=sys.stderr)
    if not selected:
        sys.exit("nothing selected -- check ENABLED, or run --list")

    print("selected:")
    for row in size_report(files, selected):
        print(f"  {row['root']}  ({row['parquet']} episodes, {row['mp4']} videos)")

    patterns = []
    for r in selected:
        patterns += [p.format(root=r) for p in META_PATTERNS]
        if not args.meta_only:
            patterns += [p.format(root=r) for p in DATA_PATTERNS]
            if not args.no_video:
                patterns += [p.format(root=r) for p in VIDEO_PATTERNS]

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    mode = ("metadata only" if args.meta_only
            else "parquet only" if args.no_video else "full")
    print(f"\ndownloading ({mode}) -> {out.resolve()}")

    snapshot_download(
        repo_id=REPO_ID, repo_type=REPO_TYPE, local_dir=str(out),
        allow_patterns=patterns, token=token, max_workers=args.workers,
    )

    manifest = {"repo": REPO_ID, "subsets": selected, "mode": mode,
                "patterns": patterns}
    (out / "download_manifest.json").write_text(json.dumps(manifest, indent=2))

    total = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    print(f"\ndone: {total/1e9:.2f} GB")
    print(f"manifest: {out/'download_manifest.json'}")
    for r in selected:
        d = out / r
        if d.exists():
            n = len(list((d / "data").rglob("*.parquet"))) if (d / "data").exists() else 0
            print(f"  {r}: {n} episodes on disk")


if __name__ == "__main__":
    main()
