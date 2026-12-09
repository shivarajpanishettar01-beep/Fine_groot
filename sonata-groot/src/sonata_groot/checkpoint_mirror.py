"""Mirror every checkpoint out of the run directory as it is written.

Why this exists
---------------
`save_total_limit` is a rotation, not a cap: HuggingFace deletes the oldest
checkpoint once the limit is exceeded, and it does not ask whether that
checkpoint was any good. This project has lost two models to it --
`checkpoint-38000`, and the 2,000-step optimum of a 10,000-step rig run whose
best checkpoint sat at one fifth of the schedule. Both were gone before anyone
scored them.

Turning rotation off is one answer and it is the wrong one on this machine: ten
checkpoints of GR00T-H is ~230 GB, and a longer schedule fills the disk
mid-run, which loses the run as well as the checkpoints. So the checkpoint is
copied somewhere else the moment it is written, and rotation is left to do its
job in the run directory.

`rsync` is used rather than `shutil.copytree` because it is restartable, does
not re-copy what is already there, and can be pointed at another host later
without changing anything here. When it is missing the callback says so once
and falls back to a plain copy.

The copy runs in a background thread. A 23 GB write already takes long enough
that blocking the training loop on a second one is a real cost, and a mirror
that delays training is a mirror somebody switches off.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
import shutil
import subprocess
import threading
from typing import Any

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class MirrorConfig:
    """A `checkpoint_mirror:` block from train.yaml."""

    dest: str
    strip_optimizer: bool = False
    background: bool = True

    def __post_init__(self) -> None:
        assert str(self.dest).strip(), "checkpoint_mirror.dest must not be empty"


def config_from_dict(cfg: dict[str, Any] | None) -> MirrorConfig | None:
    """Build from a train.yaml block. None when absent or disabled."""
    if not cfg or not cfg.get("enabled"):
        return None
    known = {f: cfg[f] for f in MirrorConfig.__dataclass_fields__ if f in cfg}
    unknown = set(cfg) - set(known) - {"enabled"}
    assert not unknown, (
        f"unknown checkpoint_mirror keys {sorted(unknown)} -- a typo here would "
        f"mirror nowhere while the config claims otherwise"
    )
    assert "dest" in known, "checkpoint_mirror.dest is required when enabled"
    return MirrorConfig(**known)


def mirror_once(src: Path, dest_root: Path, *, strip_optimizer: bool = False) -> dict[str, Any]:
    """Copy one checkpoint directory. Returns a record; never raises.

    Never raises on purpose: a failed mirror must not kill a training run that
    is otherwise fine. It is loud in the log instead, which is where anyone
    looking for the checkpoint will end up.
    """
    src = Path(src)
    dest_root = Path(dest_root)
    record: dict[str, Any] = {"src": str(src), "dest": str(dest_root / src.name)}
    try:
        dest_root.mkdir(parents=True, exist_ok=True)
        exclude: list[str] = []
        if strip_optimizer:
            # The optimizer state is ~2/3 of a checkpoint and is only needed to
            # RESUME. A mirror is for keeping a model that scored well, so the
            # latest checkpoint in the run directory stays resumable and the
            # mirror does not pay for it ten times over.
            exclude = ["--exclude=optimizer.pt", "--exclude=scheduler.pt",
                       "--exclude=rng_state*.pth"]
        if shutil.which("rsync"):
            proc = subprocess.run(
                ["rsync", "-a", "--partial", *exclude, str(src) + "/",
                 str(dest_root / src.name) + "/"],
                capture_output=True, text=True, timeout=3600,
            )
            record["tool"] = "rsync"
            record["ok"] = proc.returncode == 0
            if proc.returncode != 0:
                record["error"] = (proc.stderr or "").strip()[:500]
        else:
            logger.warning("rsync not found; falling back to shutil.copytree")
            shutil.copytree(src, dest_root / src.name, dirs_exist_ok=True)
            record["tool"] = "copytree"
            record["ok"] = True
    except Exception as exc:  # noqa: BLE001 -- a mirror must never kill a run
        record["ok"] = False
        record["error"] = f"{type(exc).__name__}: {exc}"
    if record.get("ok"):
        logger.info("mirrored %s -> %s", src.name, record["dest"])
    else:
        logger.error("MIRROR FAILED for %s: %s -- this checkpoint exists only "
                     "in the run directory and save_total_limit may rotate it "
                     "away", src.name, record.get("error"))
    return record


def install(cfg: MirrorConfig | None) -> dict[str, Any]:
    """Register a TrainerCallback that mirrors on every save.

    Call before `experiment.run`. Returns a record; a no-op when `cfg` is None.

    Hooks `on_save`, which HuggingFace fires immediately after the checkpoint
    directory is complete and before any rotation decision -- the one moment
    where the file exists and is guaranteed not to have been deleted yet.
    """
    if cfg is None:
        return {"installed": False}

    from transformers import TrainerCallback
    from transformers.trainer_callback import TrainerCallback as _TC  # noqa: F401

    import gr00t.experiment.trainer as T

    original_init = T.Gr00tTrainer.__init__
    if getattr(original_init, "_sonata_mirror_patched", False):
        return {"installed": True, "already": True, "dest": cfg.dest}

    dest_root = Path(cfg.dest).expanduser()

    class _MirrorCallback(TrainerCallback):
        def on_save(self, args, state, control, **kwargs):  # noqa: D102
            if args.local_rank not in (-1, 0):
                return control
            src = Path(args.output_dir) / f"checkpoint-{state.global_step}"
            if not src.exists():
                logger.warning("on_save fired but %s does not exist", src)
                return control
            run = lambda: mirror_once(                      # noqa: E731
                src, dest_root, strip_optimizer=cfg.strip_optimizer
            )
            if cfg.background:
                threading.Thread(target=run, daemon=False,
                                 name=f"mirror-{state.global_step}").start()
            else:
                run()
            return control

    def patched_init(self, *args: Any, **kwargs: Any) -> None:
        original_init(self, *args, **kwargs)
        self.add_callback(_MirrorCallback())

    patched_init._sonata_mirror_patched = True   # type: ignore[attr-defined]
    T.Gr00tTrainer.__init__ = patched_init
    return {"installed": True, "dest": str(dest_root),
            "strip_optimizer": cfg.strip_optimizer,
            "background": cfg.background,
            "patched": "Gr00tTrainer.__init__ (adds on_save callback)"}
