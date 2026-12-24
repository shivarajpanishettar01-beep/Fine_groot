"""The decision rule of the paper, applied to stored results (scripts/check_decision.py). Fixed before scoring."""
from __future__ import annotations

from typing import Any


def decide(tests: dict[str, dict[str, Any]], detection: tuple[int, int], false_alarm: tuple[int, int],
           rule: dict[str, Any]) -> dict[str, Any]:
    """One seed. `tests`: direction -> the `lora_vs` family of run_exact_tests.py; `detection` and `false_alarm`:
    (episodes with the event, episodes), both directions together. `passed` needs every condition."""
    for k in ("min_detection_share", "max_false_alarm_share"):
        if rule.get(k) is None:
            raise ValueError(f"{k} is empty: fix it in configs/decision_v2.yaml before looking at any score")
    if not detection[1] or not false_alarm[1]:
        raise ValueError("the rule needs both target and non-target episodes")
    c = {}
    for direction, t in tests.items():
        clock = t["time_only_frac"]
        c[f"{direction}: above time-only, p < {rule['alpha']}"] = clock["delta"] > 0 and clock["p"] < rule["alpha"]
        for m in rule["beat"]:
            c[f"{direction}: above {m}"] = t[m]["delta"] > 0
    c["replay: enough target episodes detected"] = detection[0] / detection[1] >= rule["min_detection_share"]
    c["replay: few enough false alarms"] = false_alarm[0] / false_alarm[1] <= rule["max_false_alarm_share"]
    return {"conditions": c, "detection": list(detection), "false_alarm": list(false_alarm), "passed": all(c.values())}
