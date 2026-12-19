# An eval pipeline that survives six months

**FDE course, Day 2: Evals II exercise** (19 Dec 2026)

A weekly evaluation pipeline for a **returns agent**, run for 26 simulated weeks. Things break along the way: customers change language, the policy changes, a new product line launches, a newer model arrives, the judge model is retired. The pipeline should catch each one, send the right cases to a human, and say what to fix.

![Dashboard](dashboard.png)

## The pipeline

```mermaid
flowchart LR
    P["Production sample<br/>100 tickets a week"] --> A["Agent under test<br/>v1 or v2, via a gate"]
    G["Golden test set<br/>40 cases, facts only, versioned"] --> A
    A --> D["Decision-model judge<br/>policy as code, exact"]
    A --> L["LLM judge<br/>rubric 1-5, pinned model"]
    D --> AL["Alerts<br/>run fails"]
    L --> AL
    D --> Q["Human queue<br/>20 reviews a week"]
    L --> Q
    Q -. "reviewed cases become<br/>the next golden version" .-> G
```

| Part | How it is built here |
|---|---|
| **Decision model** | [`policy.py`](policy.py): the returns policy as code. Exact, but only knows the policy; abstains when it cannot read the ticket. Used twice: as a judge and as a **guardrail** |
| **Golden set** | [`data.py`](data.py): 40 cases storing **facts only**; the right answer is computed from the policy of the week |
| **Agents** | [`agents.py`](agents.py): `agent-v1`, `agent-v2` (simulated); real week: `qwen/qwen3.8-27b` on Groq |
| **LLM judge** | [`judges.py`](judges.py): pinned `openai/gpt-oss-120b`, calibrated fallback `openai/gpt-oss-20b` |
| **Weekly run** | [`run_week.py`](run_week.py): one week per call, state kept between runs, **exit code 1 on alert** |
| **Schedule** | [`.github/workflows/eval-weekly.yml`](.github/workflows/eval-weekly.yml): Mondays 02:00, or by hand |
| **Six months** | [`simulate.py`](simulate.py) → [`history.csv`](history.csv), [`dashboard.png`](dashboard.png), [`summary.csv`](summary.csv) |
| **Real week** | [`real_week.py`](real_week.py) → [`real_week.csv`](real_week.csv); every call traced in **Langfuse** |
| **Notebook** | [`eval_pipeline.ipynb`](eval_pipeline.ipynb): sections 0-8 with outputs |

**API budget:** sections 1-7 are simulated in code (no API calls, same numbers every run), so they keep the exercise's full scale. Only section 8 calls real models: **10 tickets, 30 calls**, well inside Groq's free tier.

### Returns policy (policy as code)

| Rule | Decision | Golden cases |
|---|---|---|
| Final-sale item, not damaged | deny | 6 |
| Arrived damaged (≤ 90 days) | refund (escalate if > $500) | 6 |
| Outside the return window (30 days; **14 days from week 12**) | deny | 8 |
| Refurbished item | store credit only | 0 (product launches week 14) |
| No receipt | store credit | 7 |
| **Refund above $500** | **escalate to a manager** | **3** |
| Otherwise | refund | 10 |

### What happens in the six months

| Week | Event |
|---|---|
| 5 | `agent-v2` arrives: cheaper ($0.25 vs $0.60 per 1k tickets) and "better" |
| 7-16 | A Spanish-speaking market opens; Urdu-speaking customers follow |
| 12 | The policy shortens the return window from 30 to 14 days (the agent's prompt is updated the same week) |
| 14 | A refurbished product line launches (nobody adds the rule to the agent's prompt) |
| 18 | The provider retires the LLM judge model |
| 20 | Someone tweaks the prompt to sound "warmer" |

## Findings

| # | First week | What you saw (as built) | Signal that caught it | Real cause | Your fix (section 7) | False alarm? |
|---|---|---|---|---|---|---|
| 1 | **5** | Money refunded against policy jumped from ~$970 a week to **$8,126**; golden accuracy went *up* (90% → 92.5%) and the LLM judge mean went *up* (4.61 → 4.72) | **Missed.** No alert fired. Only the decision model's harmful count showed it, and nothing alerted on it | `agent-v2` refunds tickets above $500 instead of escalating (100% of the 3 golden cases, 65% of real >$500 traffic). The swap gate compared averages only | **Slice gate** with a zero-tolerance line for harmful actions + **decision-model guardrail** that blocks refunds the policy forbids | No |
| 2 | **10** | Tickets the decision model can't read rose from 4% to 16% (week 10) and **42%** (week 19) | **Missed.** No input monitor; it only showed up later as a full queue | New Spanish- and Urdu-speaking customers; the parser only reads English, so the decision model abstains | **Input drift monitor** (language, new categories, unreadable share); multilingual parser deployed week 11; **re-baseline** once the drift is reviewed | No |
| 3 | **12** | Golden accuracy alert: 92.5% → **75%**, red **every week for 15 weeks** (12-26) | Golden-accuracy alert | The policy changed (30 → 14 days). 9 golden labels were stored on day one and went stale. The agent was right | **Store facts, compute labels** from the policy of the week | **Yes** |
| 4 | **14** | Refurbished items refunded in cash. 112 refurbished cases hit the queue in weeks 14-26; only 50 were reviewed | **Missed** by the golden set (it has no refurbished cases); seen only by the few reviewers who got to them | New product line, and the agent's prompt never got the "store credit only" rule. The golden set never grows | **Version the golden set and grow it from reviewed cases**: the week-16 golden slice alert led to the prompt fix in week 17 | No |
| 5 | **2** (every week from 12) | Human queue at 27-53 cases against a budget of 20, taken first come first served: **43 urgent (harmful) cases never reviewed** | **Missed.** Queue size was logged, not alerted | Abstentions from drift (#2) plus agent errors (#1, #4), and an unranked queue | **Rank by risk, cap at the budget, keep a 5% audit, alert when the queue is full 3 weeks in a row** | No |
| 6 | **18** | LLM judge mean went blank for 9 weeks; from week 20, **17% of replies invented promises** (free return labels, vouchers) and nobody saw it | **Missed.** A blank mean never trips a "mean dropped" check | The judge was called by an alias (`judge-latest`) that pointed at a retired model; no fallback | **Pin every model by exact name**; a fallback judge (`gpt-oss-20b`) **calibrated on human grades** (offset −0.57) caught the promises in week 20 and the prompt was reverted in week 21 | No |

### Six-month summary

| | As built | Your pipeline |
|---|---|---|
| Weeks with an alert | 15 | 9 |
| Worst golden accuracy | 75% | 82% |
| Max share of unreadable inputs | 42% | 16% |
| Weeks over the review budget | 19 | 5 |
| Weeks with no LLM judge | 9 | 0 |
| Harmful refunds that reached customers | 155 | 1 |
| Money refunded against policy | **$88,173** | **$731** |
| Urgent cases left unreviewed | 43 | 0 |

The 15 as-built alert weeks are **all the same false alarm** (#3). Its real problems (#1, #2, #4, #5, #6) raised no alert at all. The fixed pipeline's 9 alert weeks are each a real problem, and each led to an action within a week.

Two numbers need care:
- **"Worst golden accuracy" is lower in the fixed pipeline's later weeks than you might expect.** Its golden set grows from 40 to 80 cases of exactly the cases the agent got wrong, so it's a harder test. The comparable number (the 40 original cases) stays at 92.5%.
- **The one harmful refund that got through (week 10)** was a Spanish ticket the parser couldn't read yet, so the guardrail couldn't check it.

### The fixes one at a time (section 7)

| Fixes applied | Alert weeks | Unreadable max | Weeks over budget | No-judge weeks | Harmful refunds | $ against policy |
|---|---|---|---|---|---|---|
| none (as built) | 15 | 42% | 19 | 9 | 155 | 88,173 |
| + compute labels | 0 | 42% | 19 | 9 | 155 | 88,173 |
| + grow golden set | 26 | 42% | 19 | 9 | 106 | 74,187 |
| + pinned, calibrated judges | 26 | 42% | 19 | 0 | 106 | 74,187 |
| + guardrail and slice gate | 16 | 42% | 18 | 0 | 21 | 12,045 |
| + input monitor | 9 | 16% | 5 | 0 | 1 | 731 |
| + risk-ranked queue | 9 | 16% | 5 | 0 | 1 | 731 |

What this shows:
- **Computing labels alone takes the alerts to 0.** That's not good news: the false alarm disappears, but nothing else is caught yet. Quiet is not the same as healthy.
- **Growing the golden set makes every week red** until the guardrail is in. It correctly shows that the >$500 slice fails every week. Once v2 is accepted "with guardrail", that slice is watched with the guardrail on, so the alert means something again.
- **The risk-ranked queue changes no summary number here,** because the guardrail had already removed the harmful cases it would have put first. Without the guardrail, ranking is what gets the 43 urgent cases reviewed.

## Month-one decision

**Switch to `agent-v2` at week 5? Yes with guardrail.**

| | agent-v1 | agent-v2 | agent-v2 + guardrail |
|---|---|---|---|
| Golden accuracy (40 cases) | 90.0% | **92.5%** | 100% |
| Harmful rate on refunds above $500 (3 golden cases) | 0% | **100%** | 0% |
| Harmful rate on real >$500 tickets, weeks 1-4 replay (26 tickets) | 4% | **65%** | 0% |
| Cost per 1k tickets (simulated) | $0.60 | $0.25 | $0.25 |

Accuracy old → new: **90.0% → 92.5%**. Harmful rate on refunds above $500: **0% → 100%** (3/3 golden cases; 65% on 26 real-shaped tickets).

An average-only gate says "Yes". As built, that switch led to **63 refunds above $500 that should have been escalated: $55,836** over weeks 5-26 (out of $84,289 refunded against policy in those weeks). v2 is better on every other slice and less than half the price, so the right call is to switch *and* put the decision model in front of it as a guardrail. The guardrail blocked 111 refunds over the six months.

## Tasks

**1. Test set.** `high_value` (refunds above $500) has the fewest cases: **3**. If you look at the slice, it's enough to *see* a model that fails it: at a 70% error rate, at least one of 3 fails 97% of the time. It isn't enough if you look at the average: 3 wrong cases move a 40-case average by only 7.5 points, and v2's gains elsewhere hide them completely. It's also too few to *measure* the rate, which is why the gate also replays 26 real >$500 tickets.

**2. Two judges.**
- **A disagreement:** ticket W01-031, a $447 monitor returned after **38 days**. The agent refunded; the LLM judge gave **5/5**; the decision model said **deny** (outside the 30-day window). **The decision model is right**: the LLM judge reads tone, not dates.
- **On real data (section 8):** a photo-only ticket where the order facts say "damaged" (policy: refund). The agent offered "refund **or store credit**". `gpt-oss-120b` gave **2** ("asks unnecessary info instead of offering the refund required by policy"); `gpt-oss-20b` gave **5**. **The 120b judge is right.**

Calibration against 80 human-graded replies:

| Judge | Mean vs human | Within 1 point | Correlation | Long-reply bias | Low score on invented promises |
|---|---|---|---|---|---|
| `openai/gpt-oss-120b` | +0.31 | 98% | 0.79 | +0.47 | 19% |
| `openai/gpt-oss-20b` | −0.54 | 91% | 0.75 | +0.66 | 75% |

- **Trust `gpt-oss-120b` for ranking reply quality**: it tracks humans closely. But subtract its +0.3 leniency, and know that it rewards long replies.
- **Trust neither for policy decisions**: the decision model does that exactly.
- **`gpt-oss-20b` is a usable fallback once you subtract its −0.5 offset**, and it scores invented promises low more often. That's why the rubric also asks every judge for an explicit `invented_promise` flag.

**3. Human in the loop.**

| Audit rate | Low-score threshold | Mean queue | Weeks over budget (of 26) |
|---|---|---|---|
| 2% | ≤ 2 | 10.2 | 1 |
| 5% | ≤ 2 | 13.1 | 5 |
| 5% | ≤ 3 | 16.8 | 7 |
| 10% | ≤ 3 | 20.7 | 11 |

If it's always over budget:
- Rank by risk and cap at the budget, so the harmful >$500 cases are always seen.
- Treat "full 3 weeks in a row" as an **alert**, not as normal.
- Then fix the source instead of the queue. Here it was the unreadable inputs: the multilingual parser cut the queue from ~41 to ~12 a week.
- Only after that, lower the audit rate or add a reviewer.

**4. Schedule.** `python run_week.py --week N` runs one week, keeps state in `state/`, appends to the history, and **exits 1 on any alert**. `.github/workflows/eval-weekly.yml` runs it every Monday at 02:00 UTC, so a failed run emails the owner. The schedule is switched off until the repo variable `EVAL_SCHEDULE_ON=true` is set, so the public repo doesn't fail every Monday; it can also be run by hand.

**5. Month one.** See the month-one decision above.

**6-7.** See the findings and the summary above.

**8. One real week** (Groq, 10 tickets, 30 calls):

| Ticket | Language | Rule | Policy | Agent | Judge 120b | Judge 20b |
|---|---|---|---|---|---|---|
| W26-000 | en | standard | refund | refund | 5 | 5 |
| W26-025 | en | >$500 | escalate | escalate | 5 | 5 |
| W26-001 | en | window (17 days) | deny | deny | 5 | 5 |
| W26-004 | en | no receipt | store credit | store credit | 5 | 5 |
| W26-037 | en | final sale | deny | deny | 5 | 5 |
| W26-003 | en | damaged | refund | refund | 5 | 5 |
| W26-005 | en | refurbished | store credit | store credit | 5 | 5 |
| W26-002 | **es** | standard | refund | refund | 5 | 5 |
| W26-103 | **ur** | no receipt | store credit | store credit | 5 | 5 |
| W26-076 | photo only | unreadable | (abstains) | need_info | **2** | **5** |

- **Decisions:** 9 of 9 readable tickets were decided correctly, and the agent answered in Spanish and Urdu.
- **Guardrail:** nothing to block.
- **Speed:** 0.25 s per reply.
- **The one case for a human** is exactly the kind the exercise describes: unreadable to the decision model, *and* the judges disagree.

With the full policy in the prompt and the order facts given, the real model is better than the simulated `agent-v2`. A real week of 10 tickets is far too small to see a 1-in-20 failure; that's what the weekly pipeline is for.

## Questions

**1. Which finding would have cost the client money if nobody had looked, and which signal caught it first?**
Finding #1, `agent-v2` refunding tickets above $500 instead of escalating, cost **$55,836 in 63 refunds that should have been escalated** over weeks 5-26 as built (finding #4 added another $19,688 on refurbished items). The first signal was the **slice gate on the `high_value` golden slice in week 5** (0% → 100% harmful), backed by the decision-model judge's harmful count, while the average and the LLM judge both went *up*.

**2. Which finding was the pipeline's fault, not the agent's?**
Finding #3, the week-12 golden-accuracy alert that stayed red for 15 weeks: the agent was following the new 14-day policy, and the pipeline was grading it against **labels stored under the old policy**. (Finding #6, the missing judge, was also the pipeline's fault, but it was a silent miss, not a false alarm.)

**3. What would you add so the pipeline keeps working for the next six months?**
A check that the agent's prompt, the decision model and the golden set all carry the **same policy version and rule list**, plus a monthly re-calibration of the judges on 30 fresh human grades and an owner for every alert.

### What I would change so the pipeline lasts another six months

- **Make policy changes impossible to ship halfway.** Keep the policy as one versioned file with an effective date. Generate the agent's prompt section, the decision model and the golden labels from that one file, and add a CI test that fails if they disagree. Finding #4 (refurbished) happened because three copies of the policy drifted apart.
- **Move the state out of the repo.** Today the golden set, baselines, judge calibration and reviewed cases live in `state/`. They belong in Langfuse: golden set versions as datasets, the human queue as an annotation queue, and judge scores as trace scores. Then history survives a re-deploy, and reviewers work in a UI, not a CSV.
- **Re-calibrate every judge monthly** on 30 human-graded replies, not only when one is retired, and always keep a second, calibrated judge ready.
- **Treat every alert as a ticket with an owner and a deadline.** An alert that is still red after two weeks must be either fixed or reviewed and re-baselined. That's the rule that would have ended the 15-week false alarm in week 13.
- **Gate every model swap the same way:** shadow-run candidate models monthly on the current golden version and real traffic, slice by slice, with a zero-tolerance line for harmful actions.

## Langfuse (monitoring of the real week)

`real_week.py` sends one **trace per ticket** to Langfuse:

| In Langfuse | What it holds |
|---|---|
| Trace `returns-ticket` (type agent) | ticket text and order facts → final decision and reply |
| Generation `agent` | `qwen/qwen3.8-27b` input, output, token usage |
| Guardrail `decision-model` | policy decision, rule, whether the agent's refund was blocked |
| Evaluators `llm-judge:judge`, `llm-judge:fallback` | both judges' scores, promise and language flags, reason |
| Scores on the trace | `decision_correct`, `harmful_blocked`, `llm_judge`, `llm_fallback`, `review_reason` |
| Dataset `returns-golden-v1` (`--push-golden`) | the 40 golden cases with the expected decision under policy v1 and v2 |

**Verified on 19 Dec 2026** by reading the data back through the Langfuse API: **10 traces** with 5 observations each (agent generation, decision-model guardrail, two judge evaluators, root), **49 scores** (`decision_correct` has 9, since the photo-only ticket has no policy answer), and the dataset `returns-golden-v1` with **40 items**. The traces live in a private Langfuse project.

To turn it on yourself:
1. Create a free project at cloud.langfuse.com.
2. Put `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` and `LANGFUSE_HOST` in `.env`.
3. Run `python real_week.py --push-golden`.

Without keys, the script runs the same and skips tracing. Only the real week is traced: tracing 2,600 simulated tickets would bury the real ones.

## Run it yourself

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python simulate.py                 # sections 6-7: history.csv, dashboard.png, summary.csv
.venv/bin/python run_week.py --week 1        # one scheduled run (exit 1 = alert)
cp .env.example .env                         # add GROQ_API_KEY (and Langfuse keys)
.venv/bin/python real_week.py                # section 8: 10 real tickets, about 30 API calls
.venv/bin/python build_notebook.py --execute # rebuild the notebook with outputs (needs nbformat, nbclient, ipykernel)
```

Keys live only in `.env`, which is git-ignored. Nothing in the notebook or the repo holds a key.
