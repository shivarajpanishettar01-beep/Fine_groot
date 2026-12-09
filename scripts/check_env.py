#!/usr/bin/env python3
"""Preflight: is this environment actually able to run the study?

    python scripts/check_env.py            # everything it can check
    python scripts/check_env.py --tier 1   # pure logic only
    python scripts/check_env.py --strict   # warnings become failures

Checks are grouped by what they unblock, so a partial environment reports
usefully instead of failing at the first missing thing:

    tier 1  pure logic          -- pytest, the conversion layer, the writer
    tier 2  + dataset           -- verify_dataset, needs_data tests, baselines
    tier 3  + GR00T-H and GPU   -- zero-shot, fine-tuning, model evaluation

Every failure carries the command that fixes it. Nothing here imports torch or
gr00t at module scope, so this script runs even when tier 3 is entirely absent
-- which is exactly when you most need it to tell you so.

Version pins are read from the GR00T-H checkout's own pyproject.toml rather
than duplicated here, so this cannot drift out of date relative to the thing it
is checking.
"""

from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
from dataclasses import dataclass
import importlib.metadata as md
import importlib.util
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys


REQUIRED_PYTHON = (3, 10)
"""GR00T-H's pyproject.toml declares `requires-python = "==3.10.*"`.

Not advisory. Its pinned torch/transformers/flash-attn wheels are built for
cp310, and a 3.11 environment will resolve to different ones or fail to
resolve at all.
"""

# Packages this repository itself needs, by tier. Versions are checked against
# GR00T-H's pins where it has one.
TIER1_PACKAGES = ("numpy", "scipy", "pandas", "pyarrow", "yaml", "pytest")
TIER3_PACKAGES = (
    "torch", "transformers", "diffusers", "tyro", "huggingface_hub", "flash_attn"
)

IMPORT_TO_DISTRIBUTION = {
    "yaml": "PyYAML",
    "cv2": "opencv-python-headless",
    "flash_attn": "flash-attn",
    "huggingface_hub": "huggingface-hub",
}

OK, WARN, FAIL, SKIP = "pass", "warn", "fail", "skip"
SYMBOL = {OK: "  ok  ", WARN: " warn ", FAIL: " FAIL ", SKIP: " skip "}


@dataclass
class Result:
    tier: int
    name: str
    status: str
    detail: str = ""
    fix: str = ""


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def installed_version(import_name: str) -> str | None:
    """Version of an installed distribution, or None if it is absent."""
    if importlib.util.find_spec(import_name) is None:
        return None
    for candidate in (IMPORT_TO_DISTRIBUTION.get(import_name), import_name):
        if not candidate:
            continue
        try:
            return md.version(candidate)
        except md.PackageNotFoundError:
            continue
    return "unknown"


def groot_h_pins(root: Path | None) -> dict[str, str]:
    """Exact (`==`) pins from GR00T-H's pyproject.toml, keyed by distribution.

    Parsed with a regex rather than tomllib, because tomllib is 3.11+ and this
    script has to run on the 3.10 environment it is validating.
    """
    if root is None:
        return {}
    path = root / "pyproject.toml"
    if not path.exists():
        return {}
    text = path.read_text()
    match = re.search(r"^dependencies\s*=\s*\[(.*?)^\]", text, re.S | re.M)
    if not match:
        return {}
    pins: dict[str, str] = {}
    for line in match.group(1).splitlines():
        entry = line.strip().strip(",").strip('"').strip("'")
        if not entry or entry.startswith("#"):
            continue
        entry = entry.split(";")[0].strip()            # drop environment markers
        pin = re.match(r"^([A-Za-z0-9_.\-]+)(?:\[[^\]]*\])?==([^\s]+)$", entry)
        if pin:
            pins[pin.group(1).lower().replace("_", "-")] = pin.group(2)
    return pins


def find_groot_h(explicit: str | None) -> Path | None:
    for candidate in (explicit, os.environ.get("GROOT_H_ROOT")):
        if candidate and (Path(candidate) / "gr00t").is_dir():
            return Path(candidate)
    try:
        import gr00t

        return Path(gr00t.__file__).resolve().parents[1]
    except ImportError:
        return None


# --------------------------------------------------------------------------
# Tier 1 -- pure logic
# --------------------------------------------------------------------------


def check_python() -> Result:
    actual = sys.version_info[:2]
    detail = f"{sys.version.split()[0]} at {sys.executable}"
    if actual == REQUIRED_PYTHON:
        return Result(1, "python 3.10", OK, detail)
    return Result(
        1, "python 3.10", FAIL,
        f"{detail} -- GR00T-H requires ==3.10.*",
        "conda env create -f environment.yml && conda activate sonata-groot",
    )


def check_packages(tier: int, names, pins: dict[str, str]) -> list[Result]:
    out = []
    for name in names:
        version = installed_version(name)
        distribution = IMPORT_TO_DISTRIBUTION.get(name, name).lower().replace("_", "-")
        pinned = pins.get(distribution)
        if version is None:
            out.append(
                Result(
                    tier, name, FAIL, "not installed",
                    "conda env create -f environment.yml" if tier == 1
                    else "cd GR00T-H && pip install -e .",
                )
            )
        elif pinned and version != pinned:
            out.append(
                Result(
                    tier, name, WARN,
                    f"{version} installed, GR00T-H pins {pinned}",
                    "cd GR00T-H && pip install -e . (let its pins win)",
                )
            )
        else:
            out.append(
                Result(tier, name, OK, version + (f" (pinned {pinned})" if pinned else ""))
            )
    return out


def check_ffmpeg() -> list[Result]:
    """ffmpeg lives in tier 2, not tier 1.

    Nothing in the pure-logic suite decodes video -- the writer round trip is
    parquet and metadata only. ffmpeg is needed the moment real SonATA video is
    involved, which is exactly tier 2.
    """
    out = []
    for tool in ("ffmpeg", "ffprobe"):
        path = shutil.which(tool)
        out.append(
            Result(2, tool, OK, path) if path
            else Result(
                2, tool, FAIL, "not on PATH",
                "conda install -c conda-forge ffmpeg",
            )
        )
    if not shutil.which("ffmpeg"):
        out.append(Result(2, "av1 decoder", SKIP, "ffmpeg missing"))
        return out

    try:
        listing = subprocess.run(
            ["ffmpeg", "-hide_banner", "-decoders"],
            capture_output=True, text=True, timeout=60,
        ).stdout
    except (subprocess.TimeoutExpired, OSError) as exc:
        out.append(Result(2, "av1 decoder", WARN, f"could not query ffmpeg: {exc}"))
        return out

    decoders = [
        line.split()[1]
        for line in listing.splitlines()
        if len(line.split()) > 1 and "av1" in line.lower()
    ]
    if decoders:
        out.append(Result(2, "av1 decoder", OK, ", ".join(sorted(set(decoders))[:4])))
    else:
        out.append(
            Result(
                2, "av1 decoder", FAIL,
                "this ffmpeg has no AV1 decoder; SonATA video is AV1 and will "
                "decode to nothing",
                "conda install -c conda-forge ffmpeg  (built with libdav1d)",
            )
        )
    return out


def check_package_importable() -> Result:
    try:
        import sonata_groot  # noqa: F401
    except ImportError as exc:
        return Result(
            1, "sonata_groot importable", FAIL, str(exc),
            "pip install -e .   (or run scripts from the repository root)",
        )
    return Result(1, "sonata_groot importable", OK, sonata_groot.__version__)


def check_configs() -> list[Result]:
    out = []
    try:
        from sonata_groot import runconfig as R

        configs = R.load_all_configs()
        run = R.capture(
            "preflight",
            dataset_cfg=configs["dataset"], embodiment_cfg=configs["embodiment"],
            train_cfg=configs["train"], eval_cfg=configs["eval"],
        )
        run.assert_consistent()
        out.append(
            Result(
                1, "configs consistent", OK,
                f"horizon {run.horizon} ({run.horizon / 30:.2f} s), "
                f"relative EEF + rot6d, chunk-end={run.chunk_end_policy}, "
                f"state dropout {run.state_dropout_prob}",
            )
        )
        if run.state_dropout_prob < 1.0:
            out.append(
                Result(
                    1, "vision-only", WARN,
                    f"state_dropout_prob is {run.state_dropout_prob}; the model "
                    f"will see proprioception",
                    "set state_dropout_prob: 1.0 in configs/embodiment.yaml",
                )
            )
    except AssertionError as exc:
        out.append(Result(1, "configs consistent", FAIL, str(exc), "edit configs/"))
    except Exception as exc:  # noqa: BLE001
        out.append(Result(1, "configs consistent", FAIL, f"{type(exc).__name__}: {exc}"))
    return out


def check_pytest_plugins() -> list[Result]:
    """Third-party pytest plugins that break collection before it starts.

    Shared machines commonly carry ROS 2's `launch_testing`, whose hook
    signatures no longer match modern pytest. It auto-loads via setuptools
    entry points and raises `PluginValidationError` before a single test is
    collected, with a traceback that points at pluggy and never mentions this
    repository.

    Detected rather than merely documented, because the failure looks like a
    problem with the test suite and is not one.
    """
    try:
        import importlib.metadata as md

        entry_points = md.entry_points()
        plugins = (
            entry_points.select(group="pytest11")
            if hasattr(entry_points, "select")
            else entry_points.get("pytest11", [])
        )
        names = sorted({ep.name for ep in plugins})
    except Exception as exc:  # noqa: BLE001
        return [Result(1, "pytest plugins", WARN, f"could not enumerate: {exc}")]

    suspect = sorted(n for n in names if "launch_testing" in n or n.startswith("ros"))
    if not suspect:
        return [
            Result(1, "pytest plugins", OK, ", ".join(names) if names else "none")
        ]
    return [
        Result(
            1, "pytest plugins", WARN,
            f"{suspect} auto-load and are known to break collection on shared "
            f"ROS environments",
            "run: PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest   (this suite needs "
            "no plugins), or use ./run_tests.sh",
        )
    ]


def check_git() -> Result:
    from sonata_groot.runconfig import git_commit

    commit = git_commit(Path(__file__))
    if commit is None:
        return Result(
            1, "git provenance", WARN,
            "not a git repository with a commit; runconfig.json will record "
            "'unknown' and two runs become indistinguishable",
            'git init && git add -A && git commit -m "initial"',
        )
    return Result(1, "git provenance", OK, commit[:12])


# --------------------------------------------------------------------------
# Tier 2 -- dataset
# --------------------------------------------------------------------------


def check_dataset(root_override: str | None) -> list[Result]:
    out = []
    try:
        from sonata_groot.dataset import load_dataset_config, SonataDataset

        cfg = load_dataset_config()
        if root_override:
            cfg.root = root_override
        dataset = SonataDataset(cfg)
    except FileNotFoundError as exc:
        return [
            Result(
                2, "dataset present", FAIL, str(exc),
                "python scripts/download_openh.py --out /data/openh"
                "  then  export SONATA_ROOT=/data/openh",
            )
        ]
    except Exception as exc:  # noqa: BLE001
        return [Result(2, "dataset present", FAIL, f"{type(exc).__name__}: {exc}")]

    info = dataset.info
    out.append(
        Result(
            2, "dataset present", OK,
            f"{dataset.subset_root.name}: {info.get('total_episodes')} episodes, "
            f"{info.get('fps')} fps, {info.get('codebase_version')}",
        )
    )
    out.append(
        Result(
            2, "video keys resolve", OK,
            ", ".join(f"{k}->{v}" for k, v in dataset.video_keys.items()),
        )
    )

    meta = dataset.subset_root / "meta"
    for name, tier_status in (
        ("info.json", FAIL), ("episodes.jsonl", FAIL), ("tasks.jsonl", FAIL),
        ("modality.json", WARN), ("stats.json", WARN), ("temporal_stats.json", WARN),
    ):
        if (meta / name).exists():
            out.append(Result(2, f"meta/{name}", OK))
        else:
            out.append(
                Result(
                    2, f"meta/{name}", tier_status, "missing",
                    "python scripts/run_train.py --prepare" if tier_status == WARN
                    else "re-run scripts/download_openh.py",
                )
            )

    try:
        report = dataset.load_report()
        kept = report["episodes_kept"]
        status = OK if kept > 0 else FAIL
        out.append(
            Result(
                2, "phantom filter", status,
                f"{kept} of {report['episodes_in_metadata']} episodes kept; "
                f"dropped {report['dropped_low_centre_freq']} on centre frequency",
                "" if kept else "check configs/dataset.yaml:phantom_values",
            )
        )
    except AssertionError as exc:
        out.append(
            Result(2, "phantom filter", FAIL, str(exc).splitlines()[0],
                   "check configs/dataset.yaml:phantom_values")
        )
    return out


def check_hf_token() -> Result:
    if os.environ.get("HF_TOKEN"):
        return Result(2, "HF_TOKEN", OK, "set")
    return Result(
        2, "HF_TOKEN", WARN,
        "not set -- only needed to download; the gated repo returns 401 without it",
        "export HF_TOKEN=...  and accept the dataset terms on its HF page",
    )


# --------------------------------------------------------------------------
# Tier 3 -- GR00T-H and GPU
# --------------------------------------------------------------------------


def check_torch_and_gpu() -> list[Result]:
    out = []
    if importlib.util.find_spec("torch") is None:
        return [
            Result(
                3, "torch", FAIL, "not installed",
                "git clone https://github.com/NVIDIA-Medtech/GR00T-H.git && "
                "cd GR00T-H && pip install -e .",
            )
        ]
    try:
        import torch
    except Exception as exc:  # noqa: BLE001 -- a broken install must report, not crash
        return [
            Result(
                3, "torch", FAIL,
                f"present but not importable: {type(exc).__name__}: {exc}",
                "usually a torch built against a different CUDA/MKL than the "
                "one installed. Recreate the env and let GR00T-H's pins resolve "
                "torch on their own: conda env create -f environment.yml, then "
                "cd GR00T-H && pip install -e .",
            )
        ]

    out.append(Result(3, "torch", OK, f"{torch.__version__}, cuda {torch.version.cuda}"))
    try:
        cuda_ok = torch.cuda.is_available()
    except Exception as exc:  # noqa: BLE001
        return out + [Result(3, "cuda available", FAIL, f"{type(exc).__name__}: {exc}")]
    if not cuda_ok:
        out.append(
            Result(
                3, "cuda available", FAIL,
                "torch is installed but sees no GPU",
                "check the driver and that torch matches your CUDA version",
            )
        )
        return out

    try:
        props = torch.cuda.get_device_properties(0)
    except Exception as exc:  # noqa: BLE001
        return out + [Result(3, "gpu", FAIL, f"{type(exc).__name__}: {exc}")]
    gib = props.total_memory / 2**30
    status = OK if gib >= 40 else WARN
    out.append(
        Result(
            3, "gpu", status,
            f"{props.name}, {gib:.0f} GiB, {torch.cuda.device_count()} device(s)",
            "" if status == OK else
            "under 40 GiB: lower image_crop_size or drop a stream in configs/train.yaml",
        )
    )
    return out


def check_cuda_toolchain() -> list[Result]:
    """nvcc, and whether it agrees with the CUDA torch was built against.

    This is the flash-attn check. flash-attn compiles CUDA kernels from source
    at install time, so it needs nvcc -- not just a driver -- and it needs one
    whose major version matches torch's. A mismatch produces a compile failure
    several minutes in, with an error that names neither cause.
    """
    out: list[Result] = []

    nvcc = shutil.which("nvcc")
    if not nvcc:
        out.append(
            Result(
                3, "nvcc", FAIL,
                "not on PATH -- flash-attn compiles CUDA kernels and cannot "
                "build without it",
                "conda install -c nvidia cuda-nvcc  (match your torch CUDA "
                "major version), or use a prebuilt flash-attn wheel: see "
                "README, 'If flash-attn fails'",
            )
        )
        nvcc_major = None
    else:
        version = ""
        try:
            text = subprocess.run(
                ["nvcc", "--version"], capture_output=True, text=True, timeout=60
            ).stdout
            match = re.search(r"release (\d+)\.(\d+)", text)
            version = match.group(0).replace("release ", "") if match else "?"
            nvcc_major = int(match.group(1)) if match else None
        except (subprocess.TimeoutExpired, OSError, ValueError):
            nvcc_major = None
        out.append(Result(3, "nvcc", OK, f"{version} at {nvcc}"))

    if importlib.util.find_spec("torch") is None:
        out.append(
            Result(
                3, "nvcc vs torch cuda", SKIP,
                "torch not installed yet -- install torch BEFORE flash-attn",
            )
        )
        return out

    try:
        import torch

        torch_cuda = torch.version.cuda
    except Exception as exc:  # noqa: BLE001
        return out + [
            Result(3, "nvcc vs torch cuda", WARN, f"torch unusable: {exc}")
        ]

    if not torch_cuda:
        out.append(
            Result(
                3, "nvcc vs torch cuda", FAIL,
                "this torch is a CPU build (torch.version.cuda is None); "
                "flash-attn cannot build against it",
                "install a CUDA build of torch first",
            )
        )
    elif nvcc_major is not None and nvcc_major != int(torch_cuda.split(".")[0]):
        out.append(
            Result(
                3, "nvcc vs torch cuda", FAIL,
                f"nvcc is CUDA {nvcc_major}.x but torch was built against "
                f"{torch_cuda}",
                "flash-attn will fail to compile. Match them, or use a "
                "prebuilt wheel for your exact torch/CUDA/python combination",
            )
        )
    else:
        out.append(
            Result(3, "nvcc vs torch cuda", OK, f"torch built against {torch_cuda}")
        )

    # The wheel-name fields, so a prebuilt wheel can be picked without guessing.
    try:
        import torch

        abi = bool(torch._C._GLIBCXX_USE_CXX11_ABI)
        out.append(
            Result(
                3, "flash-attn wheel tag", OK,
                f"cp{sys.version_info.major}{sys.version_info.minor}, "
                f"torch{'.'.join(torch.__version__.split('.')[:2])}, "
                f"cu{torch_cuda.split('.')[0] if torch_cuda else '?'}, "
                f"cxx11abi{str(abi).upper()}",
            )
        )
    except Exception:  # noqa: BLE001
        pass

    if importlib.util.find_spec("ninja") is None:
        out.append(
            Result(
                3, "ninja", WARN,
                "absent -- flash-attn falls back to a single-threaded build "
                "that can take hours",
                "pip install ninja",
            )
        )
    else:
        out.append(Result(3, "ninja", OK, installed_version("ninja") or "present"))

    return out


def check_groot_h(root: Path | None) -> list[Result]:
    out = []
    if root is None:
        return [
            Result(
                3, "gr00t importable", FAIL, "not installed",
                "git clone https://github.com/NVIDIA-Medtech/GR00T-H.git && "
                "cd GR00T-H && pip install -e . && export GROOT_H_ROOT=$PWD",
            )
        ]
    out.append(Result(3, "gr00t checkout", OK, str(root)))

    try:
        from sonata_groot.embodiment import SONATA_TAG_VALUE, import_open_h

        import_open_h()
        from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS

        if SONATA_TAG_VALUE in MODALITY_CONFIGS:
            horizon = len(MODALITY_CONFIGS[SONATA_TAG_VALUE]["action"].delta_indices)
            out.append(
                Result(
                    3, "SonATA embodiment registered", OK,
                    f"{SONATA_TAG_VALUE}, NVIDIA horizon {horizon}",
                )
            )
        else:
            out.append(
                Result(
                    3, "SonATA embodiment registered", FAIL,
                    f"{SONATA_TAG_VALUE} not in MODALITY_CONFIGS",
                    "set tag: NEW_EMBODIMENT in configs/embodiment.yaml",
                )
            )
    except Exception as exc:  # noqa: BLE001
        out.append(
            Result(3, "SonATA embodiment registered", FAIL, f"{type(exc).__name__}: {exc}")
        )

    entry = Path(__file__).resolve().parent / "groot_entrypoint.py"
    out.append(
        Result(3, "groot_entrypoint.py", OK if entry.exists() else FAIL, str(entry))
    )
    return out


def check_checkpoint() -> list[Result]:
    try:
        from sonata_groot.embodiment import checkpoint_report, load_embodiment_config

        cfg = load_embodiment_config()
        report = checkpoint_report(cfg.base_model)
    except Exception as exc:  # noqa: BLE001
        return [Result(3, "checkpoint", WARN, f"{type(exc).__name__}: {exc}")]

    if not report["embodiment_id_json_found"]:
        return [
            Result(
                3, "checkpoint", WARN,
                f"could not read embodiment_id.json from {report['base_model']}",
                "export HF_TOKEN=... , or download the checkpoint locally",
            )
        ]
    status = OK if report["sonata_tag_present"] else WARN
    return [
        Result(
            3, "checkpoint", status,
            f"{report['base_model']}: {report['n_embodiments']} embodiments, "
            f"sonata projector index {report['sonata_projector_index']}",
        ),
        Result(
            3, "sonata in training mix", WARN if not report["in_release_training_mix"] else OK,
            report["verdict"],
            "" if report["in_release_training_mix"]
            else "fine-tune before believing any number (README step 11)",
        ),
    ]


# --------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--tier", type=int, choices=[1, 2, 3], default=3,
                        help="highest tier to check (default 3, all of them)")
    parser.add_argument("--strict", action="store_true",
                        help="treat warnings as failures")
    parser.add_argument("--root", default=None, help="override the dataset root")
    parser.add_argument("--groot-h-root", default=None)
    args = parser.parse_args()

    groot_root = find_groot_h(args.groot_h_root)
    pins = groot_h_pins(groot_root)

    def run(tier: int, name: str, fn, *fn_args) -> list[Result]:
        """Run one check. A check that raises is a failed check, not a crash.

        The environments most in need of this script are the broken ones, and a
        traceback from the diagnostic tool tells you less than the tool would
        have.
        """
        try:
            outcome = fn(*fn_args)
        except Exception as exc:  # noqa: BLE001
            return [Result(tier, name, FAIL, f"check raised {type(exc).__name__}: {exc}")]
        return outcome if isinstance(outcome, list) else [outcome]

    results: list[Result] = []
    results += run(1, "python 3.10", check_python)
    results += run(1, "packages", check_packages, 1, TIER1_PACKAGES, pins)
    results += run(1, "sonata_groot importable", check_package_importable)
    results += run(1, "configs consistent", check_configs)
    results += run(1, "pytest plugins", check_pytest_plugins)
    results += run(1, "git provenance", check_git)

    if args.tier >= 2:
        results += run(2, "ffmpeg", check_ffmpeg)
        results += run(2, "HF_TOKEN", check_hf_token)
        results += run(2, "dataset present", check_dataset, args.root)

    if args.tier >= 3:
        results += run(3, "packages", check_packages, 3, TIER3_PACKAGES, pins)
        results += run(3, "torch", check_torch_and_gpu)
        results += run(3, "cuda toolchain", check_cuda_toolchain)
        results += run(3, "gr00t importable", check_groot_h, groot_root)
        results += run(3, "checkpoint", check_checkpoint)

    titles = {
        1: "tier 1 -- pure logic (pytest, conversion, writer)",
        2: "tier 2 -- dataset (verify_dataset, needs_data tests, baselines)",
        3: "tier 3 -- GR00T-H and GPU (zero-shot, fine-tuning, model eval)",
    }
    width = max(len(r.name) for r in results) + 2
    failures: list[Result] = []
    blocked: set[int] = set()

    for tier in sorted({r.tier for r in results}):
        print(f"\n{titles[tier]}\n{'-' * len(titles[tier])}")
        for result in [r for r in results if r.tier == tier]:
            print(f"[{SYMBOL[result.status]}] {result.name:<{width}} {result.detail}")
            if result.fix and result.status in (FAIL, WARN):
                print(f"{'':>{width + 10}} -> {result.fix}")
            if result.status == FAIL or (args.strict and result.status == WARN):
                failures.append(result)
                blocked.add(tier)

    print()
    if not failures:
        print("environment ready through tier", args.tier)
        return 0

    highest_ok = min(blocked) - 1
    print(f"{len(failures)} problem(s). Usable through tier {max(0, highest_ok)}.")
    if highest_ok >= 1:
        print("  tier 1 works now:  pytest")
    if highest_ok >= 2:
        print("  tier 2 works now:  python scripts/verify_dataset.py && "
              "python scripts/run_eval.py --baselines-only")
    return 1


if __name__ == "__main__":
    sys.exit(main())
