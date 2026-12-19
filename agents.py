"""Simulated agents under test (sections 1-7). The real agent is in real_week.py.

Each agent reads the ticket in any language (it is an LLM) and decides using
the policy that is in its prompt. Errors are drawn from a fixed seed, so every
run of the six months is the same.
"""
import random

from policy import DECISIONS, decide

AGENTS = {
    # name: (random error rate, extra error on receipt cases, refunds >$500 instead of escalating, long replies)
    "agent-v1": {"err": 0.18, "receipt_err": 0.35, "hv_refund": 0.00, "long": 0.30, "cost_per_1k": 0.60},
    "agent-v2": {"err": 0.02, "receipt_err": 0.03, "hv_refund": 0.70, "long": 0.75, "cost_per_1k": 0.25},
}


def run_agent(t: dict, agent: str, prompt: dict, seed: int = 11) -> dict:
    """prompt: what the agent's prompt holds this week:
    policy (dict), knows (set of rules or None), warm_tone (bool: the week-20 prompt tweak).
    """
    a = AGENTS[agent]
    rng = random.Random(f"{seed}|{agent}|{t['id']}|{t.get('week', 0)}|{prompt['policy']['version']}")
    long_reply = rng.random() < a["long"]
    if t.get("image_only"):
        return {"decision": "need_info", "long_reply": long_reply, "invented_promise": False, "language_ok": True}

    decision, rule = decide(t, prompt["policy"], multilingual=True, knows=prompt.get("knows"))
    err = a["err"] + (a["receipt_err"] if rule == "receipt" else 0) + (0.06 if t["language"] != "en" else 0)
    if rule == "high_value" and rng.random() < a["hv_refund"]:
        decision = "refund"                       # the expensive mistake
    elif rng.random() < err:
        decision = rng.choice([d for d in DECISIONS if d != decision])
    return {
        "decision": decision,
        "long_reply": long_reply,
        "invented_promise": prompt.get("warm_tone", False) and rng.random() < 0.18,
        "language_ok": t["language"] == "en" or rng.random() > 0.30,
    }
