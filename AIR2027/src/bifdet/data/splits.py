"""Session-held-out splits. Never by frame, never by episode within one session.

Each side of a split is a BLOCK of one or more sessions. On the source paper's data S1 = session_20261124 and
S2 = session_20261125 (vein_2); `s1_to_s2` trains on S1 and tests on S2, the direction its 0.88 / 0.18 / 0.87 come
from ("DayBack"). For the Dec 2026 capture, each block is several sessions (CAPTURE_PROTOCOL.md section 2):
override with data/splits/blocks.json, {"S1": [...sessions], "S2": [...sessions]}.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import pandas as pd

SESSIONS = {"S1": "session_20261124", "S2": "session_20261125"}      # source paper's data


def blocks() -> dict[str, tuple[str, ...]]:
    """S1/S2 -> sessions. data/splits/blocks.json if present, else the source paper's one session per block."""
    import json

    from bifdet.utils.io import SPLITS as SPLIT_DIR

    p = SPLIT_DIR / "blocks.json"
    if p.exists():
        return {k: tuple(v) for k, v in json.loads(p.read_text()).items()}
    return {k: (v,) for k, v in SESSIONS.items()}


SPLITS = {"s1_to_s2": ("S1", "S2"), "s2_to_s1": ("S2", "S1")}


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
    a, b = SPLITS[name]
    bl = blocks()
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
