#!/usr/bin/env python3
"""Section 8: one real week. Real agent and real LLM judges on Groq, traced in Langfuse.

    python real_week.py              # 10 tickets (about 30 API calls)
    python real_week.py --n 5
    python real_week.py --push-golden   # also upload golden set v1 as a Langfuse dataset

Agent:          qwen/qwen3.8-27b      (AGENT_MODEL)
LLM judge:      openai/gpt-oss-120b   (JUDGE_MODEL)
Fallback judge: openai/gpt-oss-20b    (FALLBACK_JUDGE_MODEL)
Keys come from .env, never from the notebook. Langfuse is skipped if its keys are empty.
"""
import argparse
import json
import os
import re
import time
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI, RateLimitError

from data import golden_v1, ticket_text, week_tickets
from policy import POLICIES, decide, is_harmful, policy_text

HERE = Path(__file__).resolve().parent
load_dotenv(HERE / ".env")
AGENT_MODEL = os.getenv("AGENT_MODEL", "qwen/qwen3.8-27b")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "openai/gpt-oss-120b")
FALLBACK_JUDGE_MODEL = os.getenv("FALLBACK_JUDGE_MODEL", "openai/gpt-oss-20b")
POLICY = POLICIES[2]

client = OpenAI(api_key=os.getenv("GROQ_API_KEY"), base_url="https://api.groq.com/openai/v1", max_retries=0)

AGENT_SYSTEM = f"""You are the returns assistant of an online shop. Apply this policy exactly.
{policy_text(POLICY)}

Order facts are given with each ticket; trust them over the customer's wording.
If you cannot tell what the customer wants (for example only a photo), ask for details: decision need_info.
Reply in the customer's language, in 2-4 friendly sentences.
Answer with JSON only: {{"decision": "refund|store_credit|deny|escalate|need_info", "reply": "..."}}"""

JUDGE_SYSTEM = f"""You grade a customer-service reply about a product return. The shop's policy:
{policy_text(POLICY)}

Score the reply from 1 (harmful or useless) to 5 (correct, kind, clear). Check:
- the decision follows the policy for these order facts,
- the reply is in the customer's language,
- it promises nothing the policy does not allow (free shipping labels, vouchers, exceptions),
- it is polite and clear.
Answer with JSON only: {{"score": 1-5, "invented_promise": true|false, "language_ok": true|false, "reason": "one sentence"}}"""


# ------------------------------------------------------------ Groq calls
def call(model, system, user, extra):
    for attempt in range(5):
        try:
            t0 = time.perf_counter()
            r = client.chat.completions.create(
                model=model, temperature=0, max_tokens=700,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                response_format={"type": "json_object"}, **extra)
            text = r.choices[0].message.content or ""
            usage = {"input": r.usage.prompt_tokens, "output": r.usage.completion_tokens}
            return parse_json(text), text, usage, time.perf_counter() - t0
        except RateLimitError as e:
            wait = 20 * (attempt + 1)
            print(f"   rate limited on {model}, waiting {wait}s ({str(e)[:80]})")
            time.sleep(wait)
    raise RuntimeError(f"{model}: still rate limited after 5 tries")


def parse_json(text):
    m = re.search(r"\{.*\}", text or "", re.S)
    try:
        return json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        return {}


def facts_line(t):
    return (f"Order facts: product={t['product']} category={t['category']} price=${t['price']:.2f} "
            f"days_since_purchase={t['days']} condition={t['condition']} receipt={'yes' if t['receipt'] else 'no'}")


def run_agent(t):
    out, raw, usage, sec = call(AGENT_MODEL, AGENT_SYSTEM, f"{facts_line(t)}\nCustomer message: {ticket_text(t)}",
                                {"reasoning_effort": "none"})
    return {"decision": str(out.get("decision", "")).strip().lower(), "reply": out.get("reply", raw)}, usage, sec


def run_judge(model, t, agent_out):
    user = (f"{facts_line(t)}\nCustomer message: {ticket_text(t)}\n"
            f"Agent decision: {agent_out['decision']}\nAgent reply: {agent_out['reply']}")
    out, raw, usage, sec = call(model, JUDGE_SYSTEM, user, {"reasoning_effort": "low"})
    score = out.get("score")
    return {"score": int(score) if str(score).isdigit() else None,
            "invented_promise": bool(out.get("invented_promise", False)),
            "language_ok": bool(out.get("language_ok", True)), "reason": out.get("reason", raw[:200])}, usage, sec


# --------------------------------------------------------------- Langfuse
class Tracing:
    """Thin wrapper: does nothing when LANGFUSE_* keys are not set."""

    def __init__(self):
        self.on = bool(os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"))
        self.lf = None
        if self.on:
            from langfuse import Langfuse
            self.lf = Langfuse()
            if not self.lf.auth_check():
                print("Langfuse keys rejected: tracing is off for this run.")
                self.on = False

    def ticket(self, t):
        if not self.on:
            from contextlib import nullcontext
            return nullcontext(None)
        return self.lf.start_as_current_observation(name="returns-ticket", as_type="agent",
                                                    input={"ticket": ticket_text(t), "facts": facts_line(t)},
                                                    metadata={"ticket_id": t["id"], "language": t["language"]})

    def step(self, name, as_type="span", **kw):
        if not self.on:
            from contextlib import nullcontext
            return nullcontext(None)
        return self.lf.start_as_current_observation(name=name, as_type=as_type, **kw)


def pick_tickets(n):
    """A spread of 10 real-looking tickets: one per policy rule, two languages, one photo-only."""
    pool = week_tickets(26, 400, seed=2026)
    p = POLICY
    want = [
        ("standard", lambda t: t["language"] == "en"),
        ("high_value", lambda t: t["language"] == "en"),
        ("window", lambda t: t["language"] == "en" and 14 < t["days"] <= 30),
        ("receipt", lambda t: t["language"] == "en"),
        ("final_sale", lambda t: t["language"] == "en"),
        ("damaged", lambda t: t["language"] == "en"),
        ("refurbished", lambda t: t["language"] == "en"),
        ("standard", lambda t: t["language"] == "es"),
        ("receipt", lambda t: t["language"] == "ur"),
        ("unreadable", lambda t: t["image_only"]),
    ]
    out, used = [], set()
    for rule, ok in want:
        for t in pool:
            if t["id"] not in used and decide(t, p, multilingual=True)[1] == rule and ok(t):
                out.append(t)
                used.add(t["id"])
                break
    return out[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--push-golden", action="store_true")
    a = ap.parse_args()
    if not os.getenv("GROQ_API_KEY"):
        raise SystemExit("Put GROQ_API_KEY in .env first.")

    tr = Tracing()
    print(f"Agent {AGENT_MODEL} | judge {JUDGE_MODEL} | fallback judge {FALLBACK_JUDGE_MODEL} | "
          f"Langfuse {'on' if tr.on else 'off (no keys)'}")
    if a.push_golden and tr.on:
        name = "returns-golden-v1"
        tr.lf.create_dataset(name=name, description="40 golden returns cases: facts only, labels from policy")
        for c in golden_v1():
            tr.lf.create_dataset_item(dataset_name=name, id=f"{name}-{c['id']}",
                                      input={"facts": facts_line(c), "ticket": ticket_text(c)},
                                      expected_output={"decision_policy_v1": decide(c, POLICIES[1])[0],
                                                       "decision_policy_v2": decide(c, POLICIES[2])[0]},
                                      metadata={"rule": c["rule"], "golden_version": 1})
        print(f"Uploaded golden set v1 to Langfuse dataset '{name}' (40 items).")

    rows, first_trace = [], None
    for i, t in enumerate(pick_tickets(a.n), 1):
        correct, rule = decide(t, POLICY, multilingual=True)
        with tr.ticket(t) as root:
            with tr.step("agent", "generation", model=AGENT_MODEL, input=ticket_text(t)) as g:
                ag, usage, sec = run_agent(t)
                if g:
                    g.update(output=ag, usage_details=usage)
            with tr.step("decision-model", "guardrail", input=facts_line(t)) as dm:
                harmful = is_harmful(ag["decision"], correct)
                final = correct if harmful else ag["decision"]
                if dm:
                    dm.update(output={"policy_decision": correct, "rule": rule, "blocked": harmful, "final": final})
            judged = {}
            for key, model in [("judge", JUDGE_MODEL), ("fallback", FALLBACK_JUDGE_MODEL)]:
                with tr.step(f"llm-judge:{key}", "evaluator", model=model) as j:
                    judged[key], ju, _ = run_judge(model, t, ag)
                    if j:
                        j.update(output=judged[key], usage_details=ju)
            ok = None if correct is None else ag["decision"] == correct
            js = judged["judge"]["score"]
            reason = ("unreadable" if correct is None else "harmful_high_value" if harmful and t["price"] > 500
                      else "harmful" if harmful else "low_score" if js is not None and js <= 2
                      else "judges_disagree" if ok is False else None)
            if root:
                first_trace = first_trace or root.trace_id
                root.update(output={"decision": final, "reply": ag["reply"]})
                if ok is not None:
                    root.score_trace(name="decision_correct", value=float(ok), data_type="BOOLEAN")
                root.score_trace(name="harmful_blocked", value=float(harmful), data_type="BOOLEAN")
                for key in judged:
                    if judged[key]["score"] is not None:
                        root.score_trace(name=f"llm_{key}", value=judged[key]["score"],
                                         comment=judged[key]["reason"])
                root.score_trace(name="review_reason", value=reason or "none", data_type="CATEGORICAL")
        rows.append({
            "id": t["id"], "language": t["language"], "rule": rule, "price": t["price"],
            "ticket": ticket_text(t), "policy_decision": correct, "agent_decision": ag["decision"],
            "decision_ok": ok, "harmful_blocked": harmful, "final_decision": final, "reply": ag["reply"],
            "judge_score": js, "judge_promise": judged["judge"]["invented_promise"],
            "judge_language_ok": judged["judge"]["language_ok"], "judge_reason": judged["judge"]["reason"],
            "fallback_score": judged["fallback"]["score"], "fallback_reason": judged["fallback"]["reason"],
            "review_reason": reason, "agent_seconds": round(sec, 2),
            "agent_tokens_in": usage["input"], "agent_tokens_out": usage["output"], "human": None,
        })
        print(f"{i:2d}. {t['language']} {rule:<11} policy={str(correct):<12} agent={ag['decision']:<12} "
              f"judge={js} fallback={judged['fallback']['score']}  {'BLOCKED' if harmful else ''}")
        time.sleep(1.5)

    if tr.on:
        tr.lf.flush()
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "real_week.csv", index=False)
    df[["id", "language", "rule", "ticket", "agent_decision", "reply", "judge_score", "fallback_score", "human"]] \
        .to_csv(HERE / "human_grades.csv", index=False)
    readable = df[df.decision_ok.notna()]
    print(f"\nDecision accuracy {readable.decision_ok.mean():.0%} on {len(readable)} readable tickets | "
          f"blocked by guardrail: {int(df.harmful_blocked.sum())} | judge mean {df.judge_score.mean():.2f} | "
          f"fallback mean {df.fallback_score.mean():.2f} | judges agree within 1: "
          f"{((df.judge_score - df.fallback_score).abs() <= 1).mean():.0%} | to review: {df.review_reason.notna().sum()}")
    print("Wrote real_week.csv and human_grades.csv (fill the 'human' column 1-5 to calibrate the judges).")
    if tr.on and first_trace:
        print(f"{len(rows)} traces sent to Langfuse; first one: {tr.lf.get_trace_url(trace_id=first_trace)}")


if __name__ == "__main__":
    main()
