#!/usr/bin/env python3
"""Builds eval_pipeline.ipynb (sections 0-8 of the exercise). Run: python build_notebook.py [--execute]"""
import sys
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# An eval pipeline that survives six months
**FDE course, Day 2 · Evals II.** The returns agent is scored every week by two judges; a human gets the riskiest cases.

| Part | Here |
|---|---|
| Agent under test | `agent-v1` → `agent-v2` (simulated); real week: `qwen/qwen3.8-27b` on Groq |
| Decision-model judge | `policy.py`: the returns policy as code (exact, abstains when it can't read) |
| LLM judge | rubric 1-5, pinned `openai/gpt-oss-120b`, fallback `openai/gpt-oss-20b` |
| Inputs | golden set (40 cases, facts only, versioned) + 100 production tickets a week |
| Outputs | alerts (the run fails) + human queue (20 reviews a week) |
| Monitoring | `history.csv`, `dashboard.png`; real week traced in **Langfuse** |

Sections 1-7 are simulated in code: **no API calls**, same numbers every run. Section 8 is the only part that calls real models (about 30 calls).
""")
code("""
import pandas as pd, numpy as np, subprocess, sys
from IPython.display import Image, display
pd.set_option("display.width", 200); pd.set_option("display.max_colwidth", 80)

import pipeline, policy
from data import golden_v1, week_tickets, drift
from agents import run_agent
from judges import llm_judge, human_grade, calibrate, PRIMARY_JUDGE, FALLBACK_JUDGE
from pipeline import ALL_FIXES, new_state, run_week, swap_gate, run_six_months, summary
""")

md("## 1. The test set\n40 golden cases. Each stores the **facts** of a return; the right answer is worked out from the policy of the week.")
code("""
golden = golden_v1()
g = pd.DataFrame(golden)
print(g.rule.value_counts().rename("cases").to_string())
g[["id","rule","category","price","days","condition","receipt","stored_label"]].head(8)
""")
code("""
# Is 3 cases enough to catch a model that mishandles refunds above $500?
# Replay the first four weeks of real-shaped traffic: every >$500 ticket, through both agents.
hv = [t for w in range(1, 5) for t in week_tickets(w) if policy.decide(t, policy.POLICIES[1])[1] == "high_value"]
prompt = {"policy": policy.POLICIES[1], "knows": None, "warm_tone": False}
for a in ["agent-v1", "agent-v2"]:
    bad = [run_agent(t, a, prompt)["decision"] == "refund" for t in hv]
    print(f"{a}: refunds {sum(bad)}/{len(hv)} tickets above $500 that must be escalated ({np.mean(bad):.0%})")
p_miss = 0.3 ** 3
print(f"With 3 golden cases and a 70% error rate, the slice shows at least one failure {1-p_miss:.0%} of the time,")
print("but 3 wrong cases move the 40-case AVERAGE by only 7.5 points, which a better average elsewhere hides.")
""")

md("## 2. Two judges\nScore one week with both judges, find a disagreement, then calibrate the LLM judges against human grades.")
code("""
st = new_state(ALL_FIXES)
row, queue, week1, _ = run_week(st, 1)
dis = week1[(week1.judged_ok == False) & (week1.llm >= 4)]
print(f"Week 1: decision model says WRONG but LLM judge gives >= 4 on {len(dis)} of {len(week1)} replies")
dis[["id","category","price","days","condition","receipt","decision","correct_decision","llm_raw"]].head(5)
""")
code("""
# Calibration: 80 replies (with the week-20 warm-tone prompt on, so some invent promises) graded by a human.
prompt = {"policy": policy.POLICIES[2], "knows": None, "warm_tone": True}
rows = []
for t in week_tickets(20, 80, seed=5):
    r = run_agent(t, "agent-v2", prompt); truth = policy.decide(t, policy.POLICIES[2], multilingual=True)[0]
    ok = None if truth is None else r["decision"] == truth
    rows.append({**r, "human": human_grade(r, ok, t["id"]),
                 PRIMARY_JUDGE: llm_judge(r, ok, PRIMARY_JUDGE, t["id"]),
                 FALLBACK_JUDGE: llm_judge(r, ok, FALLBACK_JUDGE, t["id"])})
cal = pd.DataFrame(rows)
calibrate(cal, [PRIMARY_JUDGE, FALLBACK_JUDGE])
""")
code("""
# The same question on the REAL week (section 8): where did the two real judges disagree?
try:
    real = pd.read_csv("real_week.csv")
    d = real[(real.judge_score - real.fallback_score).abs() >= 2]
    display(d[["id","ticket","agent_decision","reply","judge_score","judge_reason","fallback_score","fallback_reason"]])
except FileNotFoundError:
    print("Run section 8 first (python real_week.py).")
""")

md("## 3. Human in the loop\nThe queue, most urgent first, budget 20 a week. Change the audit rate or the low-score threshold and watch it.")
code("""
st = new_state(ALL_FIXES)
for w in range(1, 16):
    row, q, _, _ = run_week(st, w)
print(f"Week 15: {row['queue_demand']} cases want review, budget {pipeline.REVIEW_BUDGET}")
q[["id","reason","priority","price","language","decision","truth","llm","reviewed"]].head(12)
""")
code("""
grid = []
for audit in [0.02, 0.05, 0.10]:
    for low in [2, 3]:
        pipeline.AUDIT_RATE, pipeline.LOW_SCORE = audit, low
        h, _, _ = run_six_months(ALL_FIXES)
        grid.append({"audit rate": audit, "low-score threshold": low, "mean queue": round(h.queue_demand.mean(), 1),
                     "weeks over budget": int(h.over_budget.sum())})
pipeline.AUDIT_RATE, pipeline.LOW_SCORE = 0.05, 2
pd.DataFrame(grid)
""")

md("## 4. The schedule\nRun weeks 1 and 2 from the command line, as cron or GitHub Actions does (`.github/workflows/eval-weekly.yml`). An alert makes the run fail.")
code("""
for w in [1, 2]:
    r = subprocess.run([sys.executable, "run_week.py", "--week", str(w), "--pipeline", "as_built"], capture_output=True, text=True)
    print(r.stdout.strip(), f"\\n-> exit code {r.returncode}\\n")
print(open(".github/workflows/eval-weekly.yml").read())
""")

md("## 5. Month one: a newer model\n`agent-v2` is cheaper and \"better\". Same golden set, old against new, slice by slice.")
code("""
gate, slices = swap_gate(new_state(ALL_FIXES))
display(slices)
print(f"Accuracy old -> new: {gate['accuracy_old']:.1%} -> {gate['accuracy_new']:.1%}"
      f"   (with the decision-model guardrail: {gate['accuracy_new_guarded']:.1%})")
print(f"Harmful rate on refunds above $500: {gate['hv_harmful_old']:.0%} -> {gate['hv_harmful_new']:.0%}"
      f" on {gate['hv_cases']} cases   (with guardrail: {gate['hv_harmful_new_guarded']:.0%})")
print("Average-only gate would say:", "Yes" if gate['accuracy_new'] >= gate['accuracy_old'] else "No",
      "| slice gate says:", gate["decision"])
""")

md("## 6. Six months as built\n26 weekly runs of the pipeline most teams ship: stored labels, an unpinned judge alias, alerts on averages, no input watch, first-come queue.")
code("""
h_as, q_as, s_as = run_six_months(())
h_as[["week","agent","policy_version","golden_acc","prod_acc_true","harmful_reached","harmful_dollars",
      "unreadable_share","judge","judge_mean","queue_demand","urgent_missed","alerts"]]
""")

md("## 7. Make it last\nThe six fixes, applied one at a time, then the full comparison.")
code("""
steps, fixes = [], []
for f in [None] + ALL_FIXES:
    if f: fixes.append(f)
    h, _, _ = run_six_months(tuple(fixes))
    steps.append({"fixes": " + ".join(fixes) or "as built", **summary(h)})
pd.DataFrame(steps)
""")
code("""
h_fx, q_fx, s_fx = run_six_months(ALL_FIXES)
display(pd.DataFrame({"As built": summary(h_as), "Your pipeline": summary(h_fx)}))
for r in h_fx.itertuples():
    if r.alerts or "prompt" in r.notes or "parser" in r.notes or "calibrated" in r.notes:
        print(f"week {r.week:2d}  ALERT: {r.alerts or '-'}\\n          action: {r.notes}")
""")
code("""
import simulate
simulate.run_all()   # writes history.csv, summary.csv, fixes_one_at_a_time.csv, dashboard.png
display(Image("dashboard.png"))
""")

md("""
## 8. One real week
Real agent and real judges on Groq, every call traced in Langfuse. Keys live in `.env` (see `.env.example`), never in this notebook.
```bash
python real_week.py            # 10 tickets, about 30 calls
python real_week.py --push-golden   # also upload golden set v1 as a Langfuse dataset
```
""")
code("""
real = pd.read_csv("real_week.csv")
print(f"Decision accuracy: {real.decision_ok.dropna().mean():.0%} of {real.decision_ok.notna().sum()} readable | "
      f"blocked: {int(real.harmful_blocked.sum())} | judge mean {real.judge_score.mean():.2f} | "
      f"fallback mean {real.fallback_score.mean():.2f} | to review: {real.review_reason.notna().sum()}")
real[["id","language","rule","policy_decision","agent_decision","judge_score","fallback_score","review_reason","agent_seconds"]]
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
out = HERE / "eval_pipeline.ipynb"
if "--execute" in sys.argv:
    from nbclient import NotebookClient
    NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(HERE)}}).execute()
nbf.write(nb, out)
print("Wrote", out)
