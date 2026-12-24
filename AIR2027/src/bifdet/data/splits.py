"""Session-held-out splits. Never by frame, never by episode within one session.

Each side of a split is a BLOCK of one or more sessions. On the source paper's data S1 = session_20261124 and
S2 = session_20261125 (vein_2); `s1_to_s2` trains on S1 and tests on S2, the direction its 0.88 / 0.18 / 0.87 come
from ("DayBack"). For the Dec 2026 capture, each block is several sessions (CAPTURE_PROTOCOL.md section 2):
override with data/splits/blocks.json, {"S1": [...sessions], "S2": [...sessions]}. Runs other than the pilot must have
that file (data/<run>/splits/blocks.json).

Development splits, for choosing settings without touching the test block: `s1_dev_<session>` trains on block S1 without
<session> and scores <session>; `s2_dev_<session>` does the same in S2.

Same block or other block, with equal training size: `s2_cross_<session>` also scores <session> of S2, but trains on S1,
with as many sessions as `s2_dev_<session>` uses. The two differ only in where the training sessions come from
(scripts/compare_blocks.py). `<split>__steps<N>` is the same split under
another file name (scripts/train_groot.py --steps).
"""
from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

import pandas as pd

SESSIONS = {"S1": "session_20261124", "S2": "session_20261125"}      # source paper's data


def blocks() -> dict[str, tuple[str, ...]]:
    """S1/S2 -> sessions. data/splits/blocks.json if present, else the source paper's one session per block."""
    import json

    from bifdet.utils.io import IS_PILOT, RUN, MissingResult, SPLITS as SPLIT_DIR

    p = SPLIT_DIR / "blocks.json"
    if p.exists():
        return {k: tuple(v) for k, v in json.loads(p.read_text()).items()}
    if not IS_PILOT:
        raise MissingResult(f'run {RUN}: write {p} first, {{"S1": [sessions], "S2": [sessions]}}')
    return {k: (v,) for k, v in SESSIONS.items()}


SPLITS = {"s1_to_s2": ("S1", "S2"), "s2_to_s1": ("S2", "S1")}
_DEV = re.compile(r"(s[12])_dev_(.+)")
_CROSS = re.compile(r"(s[12])_cross_(.+)")


def base_split_name(name: str) -> str:
    """The split name without a `__steps<N>` suffix."""
    return re.sub(r"__steps\d+$", "", name)


def is_dev(name: str) -> bool:
    return _DEV.fullmatch(base_split_name(name)) is not None


def is_cross(name: str) -> bool:
    return _CROSS.fullmatch(base_split_name(name)) is not None


def cross_sessions(bl: dict[str, tuple[str, ...]], block: str, held_out: str) -> tuple[str, ...]:
    """Training sessions of `<block>_cross_<held_out>`: as many of the other block as `held_out` leaves in its own block.
    The session left out rotates with `held_out`, so every session of the other block is used equally often."""
    own, other = bl[block], bl["S2" if block == "S1" else "S1"]
    i, n = own.index(held_out), len(own) - 1
    if not 1 <= n <= len(other):
        raise ValueError(f"{block}_cross_{held_out}: needs {n} sessions of the other block, which has {len(other)}")
    k = i % len(other)
    keep = set((other[k + 1:] + other[:k + 1])[:n])
    return tuple(s for s in other if s in keep)


@dataclass(frozen=True)
class Split:
    name: str
    train_sessions: tuple[str, ...]
    test_sessions: tuple[str, ...]
    train_episodes: list[int]
    test_episodes: list[int]

    def __post_init__(self) -> None:
        if set(self.train_sessions) & set(self.test_sessions):
            raise ValueError(f"sessions on both sides: {sorted(set(self.train_sessions) & set(self.test_sessions))}")
        if set(self.train_episodes) & set(self.test_episodes):
            raise ValueError(f"episodes in both train and test: {sorted(set(self.train_episodes) & set(self.test_episodes))}")

    @property
    def train_session(self) -> str:
        """Display name of the training block (sessions joined by '+')."""
        return "+".join(self.train_sessions)

    @property
    def test_session(self) -> str:
        return "+".join(self.test_sessions)

    def is_train(self, session: pd.Series) -> pd.Series:
        return session.isin(self.train_sessions)

    def is_test(self, session: pd.Series) -> pd.Series:
        return session.isin(self.test_sessions)


def session_split(labels: pd.DataFrame, train: str | Sequence[str], test: str | Sequence[str], name: str = "") -> Split:
    """Train = every episode of the `train` session(s), test = every episode of the `test` session(s)."""
    tr = (train,) if isinstance(train, str) else tuple(train)
    te = (test,) if isinstance(test, str) else tuple(test)
    have = set(labels["session"].unique())
    for s in (*tr, *te):
        if s not in have:
            raise KeyError(f"session {s} has no labelled episodes (have {sorted(have)})")
    ep = lambda ss: sorted(int(e) for e in labels.loc[labels["session"].isin(ss), "episode"].unique())  # noqa: E731
    return Split(name or f"{'+'.join(tr)}_to_{'+'.join(te)}", tr, te, ep(tr), ep(te))


def named_split(labels: pd.DataFrame, name: str) -> Split:
    base, bl = base_split_name(name), blocks()
    dev = _DEV.fullmatch(base)
    if dev:
        block, held_out = bl[dev[1].upper()], dev[2]
        if held_out not in block:
            raise KeyError(f"{name}: session {held_out} is not in block {dev[1].upper()} {block}")
        rest = tuple(s for s in block if s != held_out)
        if not rest:
            raise ValueError(f"{name}: the block has one session, so none is left to train on")
        return session_split(labels, rest, held_out, name)
    cross = _CROSS.fullmatch(base)
    if cross:
        block, held_out = cross[1].upper(), cross[2]
        if held_out not in bl[block]:
            raise KeyError(f"{name}: session {held_out} is not in block {block} {bl[block]}")
        return session_split(labels, cross_sessions(bl, block, held_out), held_out, name)
    a, b = SPLITS[base]
    return session_split(labels, bl[a], bl[b], name)


def check_no_leakage(train: pd.DataFrame, test: pd.DataFrame) -> None:
    """Raise if any session or episode appears on both sides."""
    for col in ("session", "episode"):
        both = set(train[col]) & set(test[col])
        if both:
            raise AssertionError(f"{col} in both train and test: {sorted(both)}")


def rows(labels: pd.DataFrame, split: Split) -> tuple[pd.DataFrame, pd.DataFrame]:
    tr = labels[split.is_train(labels["session"])]
    te = labels[split.is_test(labels["session"])]
    check_no_leakage(tr, te)
    return tr, te


def episodes_of(labels: pd.DataFrame, sessions: Sequence[str]) -> list[int]:
    return sorted(int(e) for e in labels[labels["session"].isin(sessions)]["episode"].unique())
