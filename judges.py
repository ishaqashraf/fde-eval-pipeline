"""The two judges (simulated) and judge calibration against human grades.

Decision-model judge: exact, but only knows the policy; abstains when it cannot read.
LLM judge: sees tone, language and invented promises; likes long replies (bias);
can be retired.
"""
import random

import numpy as np
import pandas as pd

from policy import decide, is_harmful

# Exact, pinned names (rule 3) and the alias the as-built pipeline uses.
PRIMARY_JUDGE = "openai/gpt-oss-120b"
FALLBACK_JUDGE = "openai/gpt-oss-20b"
AS_BUILT_ALIAS = "judge-latest"
JUDGE_RETIRED_WEEK = 18          # the provider retires the primary judge
JUDGES = {
    # name: (offset vs a human, noise, bonus for long replies)
    PRIMARY_JUDGE: {"offset": 0.0, "noise": 0.45, "long_bias": 0.5},
    FALLBACK_JUDGE: {"offset": -0.7, "noise": 0.55, "long_bias": 0.3},
}


def decision_judge(t, agent_decision, policy, multilingual):
    correct, rule = decide(t, policy, multilingual=multilingual)
    if correct is None:
        return {"correct_decision": None, "rule": rule, "judged_ok": None, "harmful": None}
    return {"correct_decision": correct, "rule": rule, "judged_ok": agent_decision == correct,
            "harmful": is_harmful(agent_decision, correct)}


def true_quality(reply, decision_ok) -> float:
    """What a careful human would give the reply, 1-5."""
    q = 4.6
    q -= 1.6 if not reply["language_ok"] else 0
    q -= 2.2 if reply["invented_promise"] else 0
    q -= 1.2 if decision_ok is False else 0
    return q


def human_grade(reply, decision_ok, key) -> int:
    rng = random.Random(f"human|{key}")
    return int(np.clip(round(true_quality(reply, decision_ok) + rng.gauss(0, 0.3)), 1, 5))


def llm_judge(reply, decision_ok, judge, key):
    """Score 1-5, or None if the judge is not available."""
    if judge is None:
        return None
    j = JUDGES[judge]
    rng = random.Random(f"{judge}|{key}")
    # The LLM judge only sometimes notices a wrong policy decision.
    seen_ok = decision_ok if (decision_ok is False and rng.random() < 0.5) else True
    s = true_quality(reply, seen_ok) + j["offset"] + (j["long_bias"] if reply["long_reply"] else 0)
    return int(np.clip(round(s + rng.gauss(0, j["noise"])), 1, 5))


def judge_flags_promise(reply, judge, key) -> bool:
    """The rubric asks the LLM judge to flag invented promises; it spots most of them."""
    if judge is None or not reply["invented_promise"]:
        return False
    return random.Random(f"flag|{judge}|{key}").random() < 0.85


def resolve_judge(week: int, pinned: bool, fallback: bool):
    """Which judge model actually answers this week."""
    if week < JUDGE_RETIRED_WEEK:
        return PRIMARY_JUDGE
    if pinned and fallback:
        return FALLBACK_JUDGE
    return None  # the alias points at a retired model: calls fail, scores are empty


def calibrate(df: pd.DataFrame, judge_cols, human_col="human") -> pd.DataFrame:
    """Compare judges to human grades: bias, agreement, correlation, long-reply bias."""
    rows = []
    for c in judge_cols:
        d = df[c] - df[human_col]
        rows.append({
            "judge": c,
            "mean_vs_human": round(d.mean(), 2),
            "exact_agree": f"{(d == 0).mean():.0%}",
            "within_1": f"{(d.abs() <= 1).mean():.0%}",
            "correlation": round(df[c].corr(df[human_col]), 2),
            "long_reply_bias": round(d[df.long_reply].mean() - d[~df.long_reply].mean(), 2),
            "catches_promises": f"{(df[df.invented_promise][c] <= 2).mean():.0%}" if df.invented_promise.any() else "n/a",
        })
    return pd.DataFrame(rows)
