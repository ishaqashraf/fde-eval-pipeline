#!/usr/bin/env python3
"""Builds Eval-Pipeline-Report.pdf from the results files."""
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "Eval-Pipeline-Report.pdf"
summary = pd.read_csv(ROOT / "summary.csv", index_col=0)
real = pd.read_csv(ROOT / "real_week.csv")

INK, MUTED, LINE, TINT = (colors.HexColor(c) for c in ["#1d2330", "#5b6475", "#d9dde5", "#eef6f5"])
TEAL, RED, GREEN = colors.HexColor("#1f7a72"), colors.HexColor("#c0392b"), colors.HexColor("#2f8f5b")

title = ParagraphStyle("t", fontName="Helvetica-Bold", fontSize=21, leading=25, textColor=INK)
sub = ParagraphStyle("s", fontName="Helvetica", fontSize=10.3, leading=14, textColor=MUTED)
h2 = ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=13.5, leading=17, textColor=INK, spaceBefore=8, spaceAfter=5)
body = ParagraphStyle("b", fontName="Helvetica", fontSize=9.4, leading=12.8, textColor=INK)
small = ParagraphStyle("sm", parent=body, fontSize=8.2, leading=10.8, textColor=MUTED)
cell = ParagraphStyle("c", parent=body, fontSize=8.4, leading=10.6)
cellb = ParagraphStyle("cb", parent=cell, fontName="Helvetica-Bold")
tiny = ParagraphStyle("ti", parent=body, fontSize=7.2, leading=9)
tinyb = ParagraphStyle("tib", parent=tiny, fontName="Helvetica-Bold")
head = ParagraphStyle("hd", parent=cell, fontName="Helvetica-Bold", textColor=colors.white)
headt = ParagraphStyle("hdt", parent=tiny, fontName="Helvetica-Bold", textColor=colors.white)


def table(rows, widths, st=cell, stb=cellb, sth=head, bold_first=True, highlight=None):
    data = [[Paragraph(str(v), sth if r == 0 else (stb if c == 0 and bold_first else st)) for c, v in enumerate(row)]
            for r, row in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1)
    style = [("BACKGROUND", (0, 0), (-1, 0), INK), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, TINT]),
             ("LINEBELOW", (0, 0), (-1, -1), 0.4, LINE), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
             ("TOPPADDING", (0, 0), (-1, -1), 3.2), ("BOTTOMPADDING", (0, 0), (-1, -1), 3.2),
             ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4)]
    for r in highlight or []:
        style.append(("BACKGROUND", (0, r), (-1, r), colors.HexColor("#fdecea")))
    t.setStyle(TableStyle(style))
    return t


def image(path, width_mm):
    img = Image(str(path))
    ratio = img.imageHeight / img.imageWidth
    img.drawWidth, img.drawHeight = width_mm * mm, width_mm * mm * ratio
    return img


def callout(text, color=TEAL):
    t = Table([[Paragraph(text, body)]], colWidths=[174 * mm])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), TINT), ("LINEBEFORE", (0, 0), (0, -1), 3, color),
                           ("LEFTPADDING", (0, 0), (-1, -1), 9), ("TOPPADDING", (0, 0), (-1, -1), 6),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    return t


def decorate(canvas, doc):
    canvas.saveState()
    w, h = A4
    canvas.setFillColor(INK); canvas.rect(0, h - 9 * mm, w, 9 * mm, stroke=0, fill=1)
    canvas.setFillColor(RED); canvas.rect(0, h - 9 * mm, w * 0.35, 1.2 * mm, stroke=0, fill=1)
    canvas.setFillColor(TEAL); canvas.rect(w * 0.35, h - 9 * mm, w * 0.65, 1.2 * mm, stroke=0, fill=1)
    canvas.setFillColor(colors.white); canvas.setFont("Helvetica-Bold", 8.5)
    canvas.drawString(18 * mm, h - 6 * mm, "AN EVAL PIPELINE THAT SURVIVES SIX MONTHS")
    canvas.setFont("Helvetica", 8.5)
    canvas.drawRightString(w - 18 * mm, h - 6 * mm, "FDE course, Day 2  |  Ishaq Ashraf  |  19 Dec 2026")
    canvas.setFillColor(MUTED); canvas.setFont("Helvetica", 8)
    canvas.drawString(18 * mm, 10 * mm, "Code, notebook, history.csv: github.com/ishaqashraf/fde-eval-pipeline")
    canvas.drawRightString(w - 18 * mm, 10 * mm, f"Page {doc.page}")
    canvas.restoreState()


s = [Spacer(1, 4 * mm), Paragraph("An eval pipeline that survives six months", title), Spacer(1, 2 * mm),
     Paragraph("A weekly evaluation pipeline for a returns agent, run for 26 simulated weeks: two judges (policy as code "
               "and an LLM judge), a human queue of 20 reviews a week, alerts that fail the run, and one real week on "
               "Groq traced in Langfuse.", sub), Spacer(1, 4 * mm)]

s.append(table([
    ["", "How it is built"],
    ["Decision model", "Returns policy as code: exact, abstains when it can't read; used as judge and as guardrail"],
    ["Golden set", "40 cases storing facts only; labels computed from the policy of the week; versioned, grows from reviews"],
    ["LLM judge", "Rubric 1-5, pinned openai/gpt-oss-120b; calibrated fallback openai/gpt-oss-20b"],
    ["Schedule", "run_week.py exits 1 on alert; GitHub Actions every Monday 02:00 (eval-weekly.yml)"],
    ["API use", "Sections 1-7 simulated (no calls). Real week: 10 tickets, 30 calls on Groq; Langfuse tracing"],
], [34 * mm, 140 * mm]))

s.append(Paragraph("Six-month summary", h2))
rows = [["", "As built", "Your pipeline"]] + [[k, v["As built"], f"<b>{v['Your pipeline']}</b>"]
                                              for k, v in summary.iterrows()]
s.append(table(rows, [80 * mm, 47 * mm, 47 * mm]))
s.append(Spacer(1, 1.5 * mm))
s.append(Paragraph("The 15 as-built alert weeks are all one false alarm; none of its five real problems raised an "
                   "alert. Each of the fixed pipeline's 9 alert weeks was a real problem that led to an action within a week.",
                   small))

s.append(Paragraph("The fixes one at a time", h2))
steps = pd.read_csv(ROOT / "fixes_one_at_a_time.csv")
short = {"none (as built)": "none (as built)"}
rows = [["Fixes applied", "Alert weeks", "Unreadable max", "Over budget", "No judge", "Harmful", "$ against policy"]]
prev = []
for r in steps.itertuples(index=False):
    parts = r[0].split(" + ")
    label = r[0] if r[0].startswith("none") else "+ " + parts[-1].replace("_", " ")
    rows.append([label, r[1], r[3], r[4], r[5], r[6], r[7]])
s.append(table(rows, [48 * mm, 20 * mm, 22 * mm, 20 * mm, 18 * mm, 18 * mm, 28 * mm]))
s.append(Spacer(1, 1.5 * mm))
s.append(Paragraph("Computing labels alone takes alerts to 0: quiet, not healthy. Growing the golden set turns every week red "
                   "until v2's known >$500 risk is accepted with the guardrail. The ranked queue changes no total here "
                   "because the guardrail already removed the harmful cases it would put first.", small))

s.append(PageBreak())
s.append(image(ROOT / "dashboard.png", 174))
s.append(Paragraph("Month-one decision: switch to agent-v2 at week 5? <font color='#1f7a72'>Yes with guardrail</font>", h2))
s.append(table([
    ["", "agent-v1", "agent-v2", "agent-v2 + guardrail"],
    ["Golden accuracy (40 cases)", "90.0%", "<b>92.5%</b>", "100%"],
    ["Harmful rate, refunds above $500 (3 golden cases)", "0%", "<b>100%</b>", "0%"],
    ["Harmful rate, 26 real-shaped >$500 tickets (weeks 1-4 replay)", "4%", "<b>65%</b>", "0%"],
    ["Cost per 1k tickets (simulated)", "$0.60", "$0.25", "$0.25"],
], [80 * mm, 28 * mm, 28 * mm, 38 * mm]))
s.append(Spacer(1, 2 * mm))
s.append(callout("Accuracy old -> new: <b>90.0% -> 92.5%</b>. Harmful rate on refunds above $500: <b>0% -> 100%</b>. "
                 "An average-only gate says Yes; as built, that led to 63 refunds above $500 that should have been "
                 "escalated ($55,836, weeks 5-26). v2 wins every other slice at less than half the price, so: switch, "
                 "with the decision model in front as a guardrail (it blocked 111 refunds in six months).", RED))

s.append(PageBreak())
s.append(Paragraph("Findings", h2))
F = [
    ["#", "First week", "What you saw (as built)", "Signal that caught it", "Real cause", "Your fix", "False alarm?"],
    ["1", "5", "Refunds against policy jumped from ~$970 to $8,126 a week; golden accuracy and judge mean both went UP",
     "Missed: no alert. Only the decision model's harmful count", "agent-v2 refunds >$500 instead of escalating (3/3 golden, 65% of real traffic); average-only swap gate",
     "Slice gate with zero-tolerance harmful line + decision-model guardrail", "No"],
    ["2", "10", "Unreadable tickets 4% -> 16% (wk 10) -> 42% (wk 19)", "Missed: no input monitor; showed later as a full queue",
     "New Spanish and Urdu customers; English-only parser, decision model abstains",
     "Input drift monitor; multilingual parser (wk 11); re-baseline after review", "No"],
    ["3", "12", "Golden accuracy 92.5% -> 75%, red every week for 15 weeks", "Golden-accuracy alert",
     "Policy changed 30 -> 14 days; 9 stored labels went stale; the agent was right",
     "Store facts, compute labels from the week's policy", "<b>YES</b>"],
    ["4", "14", "Refurbished items refunded in cash; 112 such cases queued, 50 reviewed", "Missed by the golden set (no refurbished cases)",
     "New product line; agent prompt never got the store-credit rule; golden set never grows",
     "Grow the golden set from reviewed cases: slice alert wk 16, prompt fixed wk 17", "No"],
    ["5", "2 (every week from 12)", "Queue 27-53 vs budget 20, first come first served; 43 urgent cases never reviewed",
     "Missed: size logged, not alerted", "Abstentions from drift + agent errors; unranked queue",
     "Rank by risk, cap at budget, 5% audit, alert when full 3 weeks running", "No"],
    ["6", "18", "Judge mean blank for 9 weeks; from wk 20, 17% of replies invent promises", "Missed: a blank mean never trips 'mean dropped'",
     "Judge called by alias judge-latest; model retired; no fallback",
     "Pin exact names; fallback gpt-oss-20b calibrated on human grades (offset -0.57): caught promises wk 20, reverted wk 21", "No"],
]
s.append(table(F, [6 * mm, 15 * mm, 34 * mm, 28 * mm, 35 * mm, 38 * mm, 18 * mm], st=tiny, stb=tinyb, sth=headt,
               highlight=[3]))

s.append(Paragraph("Two judges and the human queue", h2))
s.append(Paragraph("<b>Disagreement.</b> W01-031: a $447 monitor refunded after 38 days. LLM judge 5/5; decision model says "
                   "deny (30-day window). <b>The decision model is right</b>: the LLM judge reads tone, not dates. "
                   "<b>On real data:</b> a photo-only ticket whose order facts say damaged (policy: refund); the agent "
                   "offered \"refund or store credit\". gpt-oss-120b gave 2, gpt-oss-20b gave 5. <b>The 120b judge is right.</b>", body))
s.append(Spacer(1, 2 * mm))
s.append(table([
    ["Judge (80 human-graded replies)", "Mean vs human", "Within 1", "Correlation", "Long-reply bias", "Low score on promises"],
    ["openai/gpt-oss-120b", "+0.31", "98%", "0.79", "+0.47", "19%"],
    ["openai/gpt-oss-20b", "-0.54", "91%", "0.75", "+0.66", "75%"],
], [50 * mm, 24 * mm, 18 * mm, 22 * mm, 26 * mm, 34 * mm]))
s.append(Spacer(1, 1.5 * mm))
s.append(Paragraph("Trust 120b for ranking reply quality (minus its +0.3 leniency); trust neither for policy decisions "
                   "(the decision model does that); 20b is a fair fallback once its -0.5 offset is removed. The rubric also "
                   "asks every judge for an explicit invented-promise flag.", small))
s.append(Spacer(1, 2 * mm))
s.append(table([
    ["Audit rate", "Low-score threshold", "Mean queue", "Weeks over budget"],
    ["2%", "<= 2", "10.2", "1"], ["5%", "<= 2", "13.1", "5"], ["5%", "<= 3", "16.8", "7"], ["10%", "<= 3", "20.7", "11"],
], [40 * mm, 44 * mm, 40 * mm, 50 * mm], bold_first=False))
s.append(Spacer(1, 1.5 * mm))
s.append(Paragraph("Always over budget: rank by risk and cap, so the harmful >$500 cases are always seen; treat 'full 3 weeks "
                   "running' as an alert; then fix the source (the multilingual parser cut the queue from ~41 to ~12 a week) "
                   "before lowering the audit rate or adding reviewers.", small))

s.append(Paragraph("One real week (Groq, 10 tickets, 30 calls)", h2))
rows = [["Ticket", "Lang", "Rule", "Policy", "Agent", "Judge 120b", "Judge 20b"]]
for r in real.itertuples():
    rows.append([r.id, r.language, r.rule.replace("_", " "), r.policy_decision if isinstance(r.policy_decision, str) else "(abstains)",
                 r.agent_decision, int(r.judge_score), int(r.fallback_score)])
s.append(table(rows, [22 * mm, 13 * mm, 27 * mm, 28 * mm, 28 * mm, 28 * mm, 28 * mm], st=tiny, stb=tinyb, sth=headt,
               highlight=[len(rows) - 1]))
s.append(Spacer(1, 1.5 * mm))
s.append(Paragraph("Agent qwen/qwen3.8-27b decided 9/9 readable tickets correctly, in Spanish and Urdu too, in 0.25 s each; "
                   "the guardrail had nothing to block. The one case for a human is unreadable to the decision model and "
                   "split the judges. Each ticket is a Langfuse trace: agent generation, decision-model guardrail, both "
                   "judges as evaluators, and scores (decision_correct, harmful_blocked, llm_judge, review_reason). Verified via the "
                   "Langfuse API: 10 traces, 49 scores, and the golden set as dataset returns-golden-v1 (40 items).", small))

s.append(Paragraph("Questions", h2))
qa = [
    ("1. Which finding would have cost the client money if nobody had looked, and which signal caught it first?",
     "Finding #1: agent-v2 refunding tickets above $500 instead of escalating cost $55,836 in 63 refunds over weeks 5-26 as "
     "built; the first signal was the slice gate on the high_value golden slice in week 5 (0% -> 100% harmful), while the "
     "average and the LLM judge both went up."),
    ("2. Which finding was the pipeline's fault, not the agent's?",
     "Finding #3: the week-12 golden-accuracy alert, red for 15 weeks, came from labels stored under the old policy while "
     "the agent correctly followed the new 14-day window."),
    ("3. What would you add so the pipeline keeps working for the next six months?",
     "A check that the agent's prompt, the decision model and the golden set all carry the same policy version and rule "
     "list, plus monthly judge re-calibration on fresh human grades and an owner for every alert."),
]
for q, a in qa:
    s.append(KeepTogether([Paragraph(f"<b>{q}</b>", body), Spacer(1, 1 * mm), callout(a, GREEN), Spacer(1, 2 * mm)]))

s.append(Paragraph("What I would change so it lasts another six months", h2))
s.append(Paragraph(
    "Make policy changes impossible to ship halfway: one versioned policy file with an effective date generates the agent's "
    "prompt section, the decision model and the golden labels, and a CI test fails if they disagree (the refurbished finding "
    "came from three copies of the policy drifting apart). Move the state out of the repo into Langfuse: golden set versions "
    "as datasets, the human queue as an annotation queue, judge scores as trace scores, so history survives a re-deploy. "
    "Re-calibrate every judge monthly on 30 human grades, not only when one is retired, and keep a calibrated second judge "
    "ready. Treat every alert as a ticket with an owner: anything red for two weeks must be fixed or reviewed and "
    "re-baselined, which would have ended the 15-week false alarm in week 13. Gate every model swap on slices with a "
    "zero-tolerance line for harmful actions, shadow-running candidates monthly on the current golden version.", body))

SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=16 * mm,
                  title="An eval pipeline that survives six months", author="Ishaq Ashraf").build(
    s, onFirstPage=decorate, onLaterPages=decorate)
print(OUT)
