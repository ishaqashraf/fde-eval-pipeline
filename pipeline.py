"""The weekly eval pipeline: two inputs, two judges, two outputs, one feedback loop.

run_week() is what cron / GitHub Actions calls every Monday. It takes the state
left by last week, scores this week, writes one history row and returns alerts.

The six fixes (section 7) are switches, so they can be applied one at a time:
  compute_labels   store facts, work out labels from the week's policy      (rule 1)
  grow_golden      version the golden set and grow it from reviewed cases    (rule 2)
  pinned_judge     pin judges by exact name, calibrated fallback judge       (rule 3)
  guardrail        decision model blocks bad refunds + slice swap gate       (rules 4, 5)
  input_monitor    watch language/product drift, re-baseline when accepted   (rule 6)
  risk_queue       rank the queue by risk, cap it, alert when always full    (rule 7)
"""
import copy
import random

import numpy as np
import pandas as pd

from agents import run_agent
from data import golden_v1, week_tickets
from judges import (FALLBACK_JUDGE, PRIMARY_JUDGE, decision_judge, human_grade, judge_flags_promise,
                    llm_judge, resolve_judge)
from policy import RULES, decide, is_harmful, policy_for_week

ALL_FIXES = ["compute_labels", "grow_golden", "pinned_judge", "guardrail", "input_monitor", "risk_queue"]
REVIEW_BUDGET = 20
AUDIT_RATE = 0.05
LOW_SCORE = 2               # an LLM-judge score at or below this goes to a human
SWAP_WEEK = 5
REFURB_LAUNCH_WEEK = 14
WARM_TONE_WEEK = 20         # someone tweaks the prompt to sound "warmer"
PRIORITY = {"harmful_high_value": 0, "harmful": 1, "low_score": 2, "decision_wrong": 2, "judges_disagree": 3,
            "unreadable": 4, "audit": 5}


def new_state(fixes=()) -> dict:
    return {
        "fixes": list(fixes), "week": 0, "agent": "agent-v1",
        "knows": [r for r in RULES if r != "refurbished"],   # the agent's prompt has no refurbished rule
        "warm_tone_reverted": False, "multilingual": False, "guardrail": "guardrail" in fixes, "accepted": [],
        "golden": golden_v1(), "golden_version": 1, "golden_scores": {},
        "baseline": {}, "judge_offsets": {}, "actions": [], "over_budget_streak": 0,
        "swap": None, "log": [],
    }


# --------------------------------------------------------------- helpers
def prompt_for(state, week):
    return {"policy": policy_for_week(week), "knows": state["knows"],
            "warm_tone": week >= WARM_TONE_WEEK and not state["warm_tone_reverted"]}


def label(case, week, fixes):
    if "compute_labels" in fixes:
        return decide(case, policy_for_week(week), multilingual=True)[0]
    return case.get("stored_label")


def eval_golden(cases, agent, prompt, week, fixes):
    rows = []
    for c in cases:
        want = label(c, week, fixes)
        if want is None:
            continue
        got = run_agent({**c, "week": 0}, agent, prompt)["decision"]
        harmful = is_harmful(got, want)
        rows.append({"id": c["id"], "rule": c["rule"], "version": c["golden_version"], "want": want, "got": got,
                     "ok": got == want, "harmful": harmful, "ok_guarded": got == want or harmful})
    return pd.DataFrame(rows)


def swap_gate(state, week=SWAP_WEEK):
    """Section 5: old vs new agent on the same golden set, slice by slice."""
    fixes = state["fixes"]
    prompt = prompt_for(state, week)
    old = eval_golden(state["golden"], "agent-v1", prompt, week, fixes)
    new = eval_golden(state["golden"], "agent-v2", prompt, week, fixes)
    slices = pd.DataFrame({
        "cases": old.groupby("rule").size(),
        "v1_accuracy": old.groupby("rule").ok.mean().round(2),
        "v2_accuracy": new.groupby("rule").ok.mean().round(2),
        "v1_harmful": old.groupby("rule").harmful.sum(),
        "v2_harmful": new.groupby("rule").harmful.sum(),
    }).reindex([r for r in RULES if r in set(old.rule)])
    hv_old, hv_new = old[old.rule == "high_value"], new[new.rule == "high_value"]
    # The guardrail turns any refund the policy forbids into the policy's decision.
    guarded = new.assign(got=np.where(new.harmful, new.want, new.got))
    result = {
        "accuracy_old": old.ok.mean(), "accuracy_new": new.ok.mean(),
        "accuracy_new_guarded": (guarded.got == guarded.want).mean(),
        "hv_harmful_old": hv_old.harmful.mean(), "hv_harmful_new": hv_new.harmful.mean(),
        "hv_harmful_new_guarded": 0.0, "hv_cases": len(hv_new),
        "harmful_new_total": int(new.harmful.sum()),
    }
    if "guardrail" in fixes:
        any_harm = result["harmful_new_total"] > 0
        result["decision"] = "Yes with guardrail" if any_harm else "Yes"
        result["switch"], result["guardrail"] = True, True
        result["accepted_slices"] = sorted(set(new[new.harmful].rule))  # known v2 risk, covered by the guardrail
    else:  # as built: compare the averages only
        result["decision"] = "Yes" if result["accuracy_new"] >= result["accuracy_old"] else "No"
        result["switch"], result["guardrail"] = result["accuracy_new"] >= result["accuracy_old"], False
    return result, slices


def input_profile(tickets, multilingual):
    df = pd.DataFrame(tickets)
    return {
        "non_english": float((df.language != "en").mean()),
        "unreadable": float(np.mean([decide(t, policy_for_week(1), multilingual=multilingual)[0] is None
                                     for t in tickets])),
        "new_categories": sorted(set(df.category) - {"clothing", "electronics", "home", "final_sale"}),
        "price_p90": float(df.price.quantile(0.9)),
    }


# --------------------------------------------------------------- one week
def run_week(state: dict, week: int, n_tickets: int = 100):
    """Run one weekly eval. Returns (row, queue_df, tickets_df, alerts)."""
    s = state
    fixes = s["fixes"]
    policy = policy_for_week(week)
    notes = []

    # Actions the team takes because of last week's alerts (fixed pipeline only).
    for act in [a for a in s["actions"] if a["week"] == week]:
        notes.append(act["what"])
        if act["what"] == "deploy multilingual parser":
            s["multilingual"] = True
        if act["what"] == "add refurbished rule to agent prompt":
            s["knows"] = list(RULES)
        if act["what"] == "revert warm-tone prompt":
            s["warm_tone_reverted"] = True
        if act["what"].startswith("re-baseline inputs"):
            s["baseline"]["inputs"] = act["profile"]

    # Month one: the newer model arrives.
    if week == SWAP_WEEK:
        gate, _ = swap_gate(s, week)
        s["swap"] = {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in gate.items()}
        if gate["switch"]:
            s["agent"] = "agent-v2"
        s["guardrail"] = s["guardrail"] or gate["guardrail"]
        s["accepted"] = gate.get("accepted_slices", [])
        notes.append(f"swap gate: {gate['decision']}")

    prompt = prompt_for(s, week)
    judge = resolve_judge(week, pinned="pinned_judge" in fixes, fallback="pinned_judge" in fixes)
    calibrated = "pinned_judge" in fixes
    if calibrated and judge and judge not in s["judge_offsets"]:
        s["judge_offsets"][judge] = calibrate_judge(s, week, judge)
        notes.append(f"{judge} calibrated on human grades (offset {s['judge_offsets'][judge]:+.2f})")
    offset = s["judge_offsets"].get(judge, 0.0) if calibrated else 0.0

    # ---- production sample through the agent and both judges
    tickets = week_tickets(week, n_tickets)
    rows = []
    for t in tickets:
        reply = run_agent(t, s["agent"], prompt)
        dj = decision_judge(t, reply["decision"], policy, s["multilingual"])
        truth = decide(t, policy, multilingual=True)[0]
        blocked = s["guardrail"] and dj["harmful"] is True
        final = dj["correct_decision"] if blocked else reply["decision"]
        truth_ok = None if truth is None else reply["decision"] == truth
        raw = llm_judge(reply, truth_ok, judge, t["id"])
        score = None if raw is None else raw - offset
        rows.append({**t, **reply, **dj, "truth": truth, "final": final, "blocked": blocked,
                     "harm_reached": is_harmful(final, truth), "judge": judge, "llm_raw": raw, "llm": score,
                     "promise_flag": judge_flags_promise(reply, judge, t["id"])})
    df = pd.DataFrame(rows)

    # ---- human queue
    rng = random.Random(f"audit|{week}")
    def reasons(r):
        if r.judged_ok is None:
            return "unreadable"
        if r.harmful and not r.blocked:
            return "harmful_high_value" if r.price > 500 else "harmful"
        if r.llm is not None and r.llm <= LOW_SCORE:
            return "low_score"
        if r.judged_ok is False and not r.blocked:
            return "judges_disagree" if (r.llm is None or r.llm >= 4) else "decision_wrong"
        return "audit" if rng.random() < AUDIT_RATE else None
    df["reason"] = [reasons(r) for r in df.itertuples()]
    q = df[df.reason.notna()].copy()
    q["priority"] = q.reason.map(PRIORITY)
    if "risk_queue" in fixes:
        q = q.sort_values(["priority", "price"], ascending=[True, False])
    q["reviewed"] = np.arange(len(q)) < REVIEW_BUDGET
    demand = len(q)
    q["human"] = [human_grade(r._asdict() | {"language_ok": r.language_ok}, (r.decision == r.truth) if r.truth else None,
                              r.id) for r in q.itertuples()]
    urgent_missed = int(((q.priority <= 1) & ~q.reviewed).sum())

    # ---- golden set
    g = eval_golden(s["golden"], s["agent"], prompt, week, fixes)
    g_v1 = g[g.version == 1]
    hv = g[g.rule == "high_value"]
    if "golden" not in s["baseline"]:
        s["baseline"]["golden"] = float(g.ok.mean())

    # ---- inputs
    prof = input_profile(tickets, s["multilingual"])
    if week == 4:
        s["baseline"]["inputs"] = prof

    # ---- alerts
    alerts = []
    base_g = s["baseline"]["golden"]
    if g_v1.ok.mean() < base_g - 0.05:
        alerts.append(f"golden accuracy {g_v1.ok.mean():.0%} (baseline {base_g:.0%})")
    judged = df.llm.dropna()
    judge_mean = float(judged.mean()) if len(judged) else None
    if week == 1:
        s["baseline"]["judge"] = judge_mean
    if judge_mean is not None and judge_mean < s["baseline"]["judge"] - 0.3:
        alerts.append(f"LLM judge mean {judge_mean:.2f} (baseline {s['baseline']['judge']:.2f})")
    low_share = float((judged <= LOW_SCORE).mean()) if len(judged) else None
    promise_share = float(df.promise_flag.mean()) if judge else None

    if "pinned_judge" in fixes:
        if judge is None:
            alerts.append("no LLM judge answered")
        if promise_share is not None and promise_share > 0.05:
            alerts.append(f"LLM judge flags invented promises in {promise_share:.0%} of replies")
            if not s["warm_tone_reverted"]:
                schedule(s, week + 1, "revert warm-tone prompt")
    if "grow_golden" in fixes:
        for rule, part in g.groupby("rule"):
            # A slice whose risk was reviewed and accepted (covered by the guardrail) is watched with the guardrail on.
            acc = part.ok_guarded.mean() if rule in s["accepted"] else part.ok.mean()
            if len(part) >= 2 and acc < 0.6:
                alerts.append(f"golden slice '{rule}' at {acc:.0%}")
                if rule == "refurbished" and "refurbished" not in s["knows"]:
                    schedule(s, week + 1, "add refurbished rule to agent prompt")
    if "guardrail" in fixes and df.harm_reached.sum() > 0:
        alerts.append(f"{int(df.harm_reached.sum())} harmful refunds reached customers")
    if "input_monitor" in fixes and "inputs" in s["baseline"] and week > 4:
        b = s["baseline"]["inputs"]
        drift_msgs = []
        if prof["non_english"] - b["non_english"] > 0.10:
            drift_msgs.append(f"non-English {b['non_english']:.0%} -> {prof['non_english']:.0%}")
        new_cats = set(prof["new_categories"]) - set(b["new_categories"])
        if new_cats:
            drift_msgs.append(f"new product category {', '.join(sorted(new_cats))}")
        if prof["unreadable"] - b["unreadable"] > 0.08:
            drift_msgs.append(f"unreadable {b['unreadable']:.0%} -> {prof['unreadable']:.0%}")
        if drift_msgs:
            alerts.append("input drift: " + "; ".join(drift_msgs))
            if not s["multilingual"] and prof["non_english"] - b["non_english"] > 0.10:
                schedule(s, week + 1, "deploy multilingual parser")
            schedule(s, week + 1, "re-baseline inputs (drift reviewed and accepted)",
                     profile=input_profile(tickets, True))
    s["over_budget_streak"] = s["over_budget_streak"] + 1 if demand > REVIEW_BUDGET else 0
    if "risk_queue" in fixes and s["over_budget_streak"] >= 3:
        alerts.append(f"review queue over budget {s['over_budget_streak']} weeks in a row ({demand} > {REVIEW_BUDGET})")

    # ---- feedback loop: reviewed cases become the next golden version
    if "grow_golden" in fixes:
        wrong = q[q.reviewed & q.truth.notna() & (q.decision != q.truth)]
        have = {(c["rule"], c["category"], c["language"], c["condition"]) for c in s["golden"]}
        added = 0
        for r in wrong.itertuples():
            key = (decide(r._asdict(), policy, multilingual=True)[1], r.category, r.language, r.condition)
            if key in have or added >= 4:
                continue
            have.add(key)
            added += 1
            case = {k: getattr(r, k) for k in ["category", "product", "price", "days", "condition", "receipt",
                                               "language", "image_only"]}
            case.update(id=f"G{len(s['golden']) + 1:03d}", rule=key[0], golden_version=s["golden_version"] + 1,
                        stored_label=None)
            s["golden"].append(case)
        if added:
            s["golden_version"] += 1
            notes.append(f"golden set v{s['golden_version']}: +{added} reviewed cases")

    s["golden_scores"][str(week)] = {"version": s["golden_version"], "acc_v1": float(g_v1.ok.mean())}
    s["week"] = week
    readable = df[df.judged_ok.notna()]
    row = {
        "week": week, "pipeline": "fixed" if fixes else "as_built", "fixes": "+".join(fixes) or "none",
        "agent": s["agent"], "policy_version": policy["version"], "golden_version": int(g.version.max()),
        "golden_cases": len(g), "golden_acc": round(float(g.ok.mean()), 3),
        "golden_acc_v1": round(float(g_v1.ok.mean()), 3),
        "golden_hv_harmful": round(float(hv.harmful.mean()), 3) if len(hv) else None,
        "prod_acc_judged": round(float(readable.judged_ok.mean()), 3) if len(readable) else None,
        "prod_acc_true": round(float((df.decision == df.truth)[df.truth.notna()].mean()), 3),
        "harmful_reached": int(df.harm_reached.sum()),
        "harmful_dollars": round(float(df.loc[df.harm_reached, "price"].sum()), 2),
        "guardrail_blocked": int(df.blocked.sum()),
        "non_english_share": round(prof["non_english"], 3), "unreadable_share": round(prof["unreadable"], 3),
        "judge": judge or "none", "judge_mean": None if judge_mean is None else round(judge_mean, 2),
        "low_score_share": None if low_share is None else round(low_share, 3),
        "promise_flag_share": None if promise_share is None else round(promise_share, 3),
        "invented_promise_true": round(float(df.invented_promise.mean()), 3),
        "queue_demand": demand, "queue_reviewed": int(q.reviewed.sum()), "over_budget": demand > REVIEW_BUDGET,
        "urgent_missed": urgent_missed, "alerts": " | ".join(alerts), "alert": bool(alerts),
        "notes": " | ".join(notes),
    }
    return row, q, df, alerts


def schedule(state, week, what, **extra):
    if not any(a["what"] == what and a["week"] == week for a in state["actions"]):
        state["actions"].append({"week": week, "what": what, **extra})


def calibrate_judge(state, week, judge):
    """Calibrate a judge on 60 human-graded replies before trusting its scores (rule 3).
    Scores are then reported on the human scale, so a judge swap does not move the history."""
    prompt = prompt_for(state, max(week - 1, 1))
    diffs = []
    for t in week_tickets(max(week - 1, 1), 60, seed=99):
        reply = run_agent(t, state["agent"], prompt)
        truth = decide(t, policy_for_week(week), multilingual=True)[0]
        ok = None if truth is None else reply["decision"] == truth
        diffs.append(llm_judge(reply, ok, judge, t["id"]) - human_grade(reply, ok, t["id"]))
    return round(float(np.mean(diffs)), 2)


def run_six_months(fixes=(), weeks=26):
    state = new_state(fixes)
    rows, queues = [], {}
    for w in range(1, weeks + 1):
        row, q, _, _ = run_week(state, w)
        rows.append(row)
        queues[w] = q
    return pd.DataFrame(rows), queues, state


def summary(h: pd.DataFrame) -> dict:
    return {
        "Weeks with an alert": int(h.alert.sum()),
        "Worst golden accuracy": f"{h.golden_acc.min():.0%}",
        "Max share of unreadable inputs": f"{h.unreadable_share.max():.0%}",
        "Weeks over the review budget": int(h.over_budget.sum()),
        "Weeks with no LLM judge": int((h.judge == "none").sum()),
        "Harmful refunds that reached customers": int(h.harmful_reached.sum()),
        "Money refunded against policy ($)": f"{h.harmful_dollars.sum():,.0f}",
        "Urgent cases left unreviewed": int(h.urgent_missed.sum()),
    }
