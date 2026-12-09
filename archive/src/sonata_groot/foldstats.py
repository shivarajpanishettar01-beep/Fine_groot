"""Paired-fold comparison for leave-one-episode-out experiments.

Nothing else in this codebase does interval or paired statistics, and every rig
number reported before 2026-09-12 was a single point on a single held-out
episode with no way to separate signal from episode difficulty.

**Why paired.** Episode difficulty dominates. Measured 2026-09-11, `copy_last`
ranges 0.25-0.56 mm across the six `clp` episodes -- a 2.2x spread, larger than
any plausible model effect. Comparing mean(A) against mean(B) buries the signal
in that variance. Comparing A_i - B_i on the SAME held-out episode cancels it.

**Why the sign test.** Six folds. A t-test on six points quotes a p-value it has
not earned. The exact binomial sign test is the honest instrument at this size:
6/6 gives p=0.031, 5/6 gives p=0.11, 4/6 is nothing.

**The decision rule** (docs/EXPERIMENT_PLAN.md 5a), fixed in advance: an arm is
better only if it wins in >= `min_wins` of n folds AND its mean paired
difference exceeds the fold-to-fold spread. Anything else is "no difference
detected" -- a finding, not a failure.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from math import comb
from typing import Any, Mapping, Sequence


def sign_test(diffs: Sequence[float]) -> dict[str, Any]:
    """Two-sided exact binomial sign test. Zeros are dropped, as is standard.

    `wins` counts diffs < 0, i.e. the FIRST arm scoring lower. These are error
    metrics, so lower is better.
    """
    nonzero = [d for d in diffs if d != 0.0]
    n = len(nonzero)
    wins = sum(1 for d in nonzero if d < 0)
    if n == 0:
        return {"n": 0, "wins": 0, "p_value": 1.0, "ties_dropped": len(diffs)}
    k = min(wins, n - wins)
    tail = sum(comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return {"n": n, "wins": wins, "p_value": min(1.0, 2 * tail),
            "ties_dropped": len(diffs) - n}


def spread(values: Sequence[float]) -> float:
    """max - min. Deliberately not a standard deviation: at n=6 the range is
    the more honest description, and it is what the decision rule compares to."""
    return (max(values) - min(values)) if values else 0.0


@dataclass
class Comparison:
    metric: str
    folds: list[str]
    a_name: str
    b_name: str
    a_scores: list[float]
    b_scores: list[float]
    diffs: list[float]          # a - b, per fold; negative means a is better
    a_mean: float
    b_mean: float
    a_spread: float
    b_spread: float
    mean_diff: float
    sign: dict[str, Any]
    winner: str | None
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compare_arms(
    a: Mapping[str, float],
    b: Mapping[str, float],
    *,
    a_name: str = "A",
    b_name: str = "B",
    metric: str = "trans_mae_mm",
    min_wins: int | None = None,
) -> Comparison:
    """Compare two arms fold by fold. Keys are fold ids and must match exactly.

    `min_wins` defaults to ceil(5/6 * n) -- the ">= 5 of 6" rule generalised.
    A missing fold on either side is an error, not something to average over:
    an unpaired comparison is the thing this module exists to prevent.
    """
    missing_a, missing_b = set(b) - set(a), set(a) - set(b)
    assert not missing_a and not missing_b, (
        f"folds do not match: {a_name} lacks {sorted(missing_a)}, "
        f"{b_name} lacks {sorted(missing_b)}. Pairing requires the same "
        f"held-out episodes on both sides."
    )
    folds = sorted(a)
    assert folds, "no folds to compare"

    av = [float(a[f]) for f in folds]
    bv = [float(b[f]) for f in folds]
    diffs = [x - y for x, y in zip(av, bv)]
    n = len(folds)
    need = min_wins if min_wins is not None else -(-5 * n // 6)

    st = sign_test(diffs)
    mean_diff = sum(diffs) / n
    a_sp, b_sp = spread(av), spread(bv)
    worst_spread = max(a_sp, b_sp)

    winner, reason = None, ""
    if st["wins"] >= need and abs(mean_diff) > worst_spread:
        winner = a_name
        reason = (f"{a_name} wins {st['wins']}/{n} folds (need {need}) and "
                  f"|mean diff| {abs(mean_diff):.4f} > fold spread "
                  f"{worst_spread:.4f}")
    elif (n - st["wins"]) >= need and abs(mean_diff) > worst_spread:
        winner = b_name
        reason = (f"{b_name} wins {n - st['wins']}/{n} folds (need {need}) and "
                  f"|mean diff| {abs(mean_diff):.4f} > fold spread "
                  f"{worst_spread:.4f}")
    else:
        reason = (
            f"no difference detected: {a_name} wins {st['wins']}/{n} "
            f"(need {need}), |mean diff| {abs(mean_diff):.4f} vs fold spread "
            f"{worst_spread:.4f}. Report this as the result."
        )

    return Comparison(
        metric=metric, folds=folds, a_name=a_name, b_name=b_name,
        a_scores=av, b_scores=bv, diffs=diffs,
        a_mean=sum(av) / n, b_mean=sum(bv) / n,
        a_spread=a_sp, b_spread=b_sp, mean_diff=mean_diff,
        sign=st, winner=winner, reason=reason,
    )


def format_table(c: Comparison, baseline: Mapping[str, float] | None = None) -> str:
    """The §5a table. `baseline` (per-fold copy_last) adds ratio columns, which
    are what makes folds commensurable -- raw mm across episodes are not."""
    w = 18
    head = f"{'fold (held out)':<{w}}"
    if baseline is not None:
        head += f"{'copy_last':>11}"
    head += f"{c.a_name:>12}{c.b_name:>12}{'A-B':>10}"
    lines = [head, "-" * len(head)]
    for i, f in enumerate(c.folds):
        row = f"{f:<{w}}"
        if baseline is not None:
            row += f"{baseline[f]:>11.4f}"
        row += f"{c.a_scores[i]:>12.4f}{c.b_scores[i]:>12.4f}{c.diffs[i]:>+10.4f}"
        lines.append(row)
    lines.append("-" * len(head))
    pad = " " * (11 if baseline is not None else 0)
    lines.append(f"{'mean':<{w}}{pad}{c.a_mean:>12.4f}{c.b_mean:>12.4f}"
                 f"{c.mean_diff:>+10.4f}")
    lines.append(f"{'spread (max-min)':<{w}}{pad}{c.a_spread:>12.4f}"
                 f"{c.b_spread:>12.4f}")
    lines.append("")
    lines.append(f"{c.a_name} beats {c.b_name} in {c.sign['wins']} of "
                 f"{c.sign['n']} folds (sign test p={c.sign['p_value']:.3f})")
    lines.append(f"verdict: {c.winner or 'NO DIFFERENCE DETECTED'}")
    lines.append(f"  {c.reason}")
    return "\n".join(lines)
