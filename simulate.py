#!/usr/bin/env python3
"""Sections 6 and 7: 26 weekly runs as built, the fixes one at a time, and your pipeline.

Writes history.csv, summary.csv, fixes_one_at_a_time.csv and dashboard.png.
No API calls: every model here is simulated, so it is free and repeatable.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from judges import JUDGE_RETIRED_WEEK
from pipeline import ALL_FIXES, REVIEW_BUDGET, SWAP_WEEK, WARM_TONE_WEEK, REFURB_LAUNCH_WEEK, run_six_months, summary
from policy import POLICY_CHANGE_WEEK

HERE = Path(__file__).resolve().parent
AS_BUILT, FIXED = "#c0392b", "#2f6fb0"


def run_all():
    h_as, q_as, s_as = run_six_months(())
    h_fx, q_fx, s_fx = run_six_months(ALL_FIXES)
    history = pd.concat([h_as, h_fx], ignore_index=True)
    history.to_csv(HERE / "history.csv", index=False)

    table = pd.DataFrame({"As built": summary(h_as), "Your pipeline": summary(h_fx)})
    table.to_csv(HERE / "summary.csv")

    steps, fixes = [], []
    for f in [None] + ALL_FIXES:
        if f:
            fixes.append(f)
        h, _, _ = run_six_months(tuple(fixes))
        steps.append({"fixes applied": " + ".join(fixes) or "none (as built)", **summary(h)})
    pd.DataFrame(steps).to_csv(HERE / "fixes_one_at_a_time.csv", index=False)

    dashboard(h_as, h_fx)
    return history, table, pd.DataFrame(steps), (q_as, q_fx), (s_as, s_fx)


def dashboard(a, f, path=None):
    fig, ax = plt.subplots(3, 2, figsize=(14, 11), sharex=True)
    w = a.week
    events = [(SWAP_WEEK, "v2 swap"), (POLICY_CHANGE_WEEK, "policy v2"), (REFURB_LAUNCH_WEEK, "refurbished"),
              (JUDGE_RETIRED_WEEK, "judge retired"), (WARM_TONE_WEEK, "warm-tone prompt")]

    def panel(axis, col, title, fmt=None, budget=None, ylim=None):
        axis.plot(w, a[col], "-o", ms=3.5, color=AS_BUILT, label="As built")
        axis.plot(w, f[col], "-o", ms=3.5, color=FIXED, label="Your pipeline")
        if budget is not None:
            axis.axhline(budget, ls="--", color="#555", lw=1)
            axis.annotate(f"budget {budget}", (26, budget), ha="right", va="bottom", fontsize=8, color="#555")
        if ylim:
            axis.set_ylim(*ylim)
        if fmt == "pct":
            axis.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        axis.set_title(title, fontsize=11, loc="left")
        for x, _ in events:
            axis.axvline(x, color="#bbb", lw=0.8, ls=":")
        axis.spines[["top", "right"]].set_visible(False)

    panel(ax[0, 0], "golden_acc_v1", "Golden accuracy (40 original cases)", "pct", ylim=(0.6, 1.0))
    panel(ax[0, 1], "harmful_dollars", "Money refunded against policy, $ per week")
    panel(ax[1, 0], "unreadable_share", "Share of tickets the decision model can't read", "pct")
    panel(ax[1, 1], "queue_demand", "Cases sent to the human queue", budget=REVIEW_BUDGET)
    panel(ax[2, 0], "judge_mean", "LLM judge mean score (gap = no judge)", ylim=(3.5, 5))
    ax[2, 1].bar(w - 0.2, a.alert.astype(int), 0.4, color=AS_BUILT, label="As built")
    ax[2, 1].bar(w + 0.2, f.alert.astype(int), 0.4, color=FIXED, label="Your pipeline")
    ax[2, 1].set_yticks([0, 1], ["ok", "alert"])
    ax[2, 1].set_title("Weeks with an alert (run fails)", fontsize=11, loc="left")
    ax[2, 1].spines[["top", "right"]].set_visible(False)
    for x, lab in events:
        ax[0, 0].annotate(lab, (x, 0.995), rotation=90, va="top", ha="right", fontsize=7.5, color="#666")
        ax[2, 1].axvline(x, color="#bbb", lw=0.8, ls=":")
    for axis in ax[2]:
        axis.set_xlabel("week")
    ax[0, 0].legend(loc="lower left", frameon=False)
    fig.suptitle("Returns agent: 26 weekly eval runs, as built vs your pipeline", fontsize=14, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path or HERE / "dashboard.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    history, table, steps, _, (s_as, s_fx) = run_all()
    pd.set_option("display.width", 200)
    print(table.to_string())
    print()
    print(steps.to_string(index=False))
    print("\nSwap gate (fixed):", {k: v for k, v in s_fx["swap"].items()})
    print("\nWrote history.csv, summary.csv, fixes_one_at_a_time.csv, dashboard.png")
