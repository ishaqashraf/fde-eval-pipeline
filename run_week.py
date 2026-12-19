#!/usr/bin/env python3
"""Run ONE weekly eval, the way cron or GitHub Actions does every Monday at 02:00.

    python run_week.py --week 1
    python run_week.py --week 2 --pipeline as_built

State (golden set version, baselines, judge calibration) is kept in
state/<pipeline>.json between runs, and each run appends one row to
history_<pipeline>.csv. The exit code is 1 when there is an alert, so the
scheduled job fails and someone is told.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from pipeline import ALL_FIXES, new_state, run_week

HERE = Path(__file__).resolve().parent


def _json(o):
    return o.item() if hasattr(o, "item") else str(o)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--week", type=int, required=True)
    ap.add_argument("--pipeline", choices=["fixed", "as_built"], default="fixed")
    ap.add_argument("--reset", action="store_true", help="start from week 1 again")
    a = ap.parse_args()

    state_file = HERE / "state" / f"{a.pipeline}.json"
    hist_file = HERE / f"history_{a.pipeline}.csv"
    state_file.parent.mkdir(exist_ok=True)
    if a.reset or a.week == 1:
        state_file.unlink(missing_ok=True)
        hist_file.unlink(missing_ok=True)
    state = json.loads(state_file.read_text()) if state_file.exists() else new_state(
        ALL_FIXES if a.pipeline == "fixed" else ())
    if state["week"] != a.week - 1:
        sys.exit(f"State is at week {state['week']}; run week {state['week'] + 1} next (or --reset).")

    row, queue, _, alerts = run_week(state, a.week)
    state_file.write_text(json.dumps(state, default=_json))
    pd.DataFrame([row]).to_csv(hist_file, mode="a", header=not hist_file.exists(), index=False)
    queue.to_csv(HERE / "state" / f"queue_{a.pipeline}_week{a.week:02d}.csv", index=False)

    print(f"Week {a.week} [{a.pipeline}]  agent={row['agent']}  golden v{row['golden_version']} "
          f"acc={row['golden_acc']:.0%}  judge={row['judge']} mean={row['judge_mean']}  "
          f"queue {row['queue_demand']}/{20}  unreadable={row['unreadable_share']:.0%}")
    if row["notes"]:
        print("  notes:", row["notes"])
    if alerts:
        for al in alerts:
            print("  ALERT:", al)
        sys.exit(1)
    print("  no alerts")


if __name__ == "__main__":
    main()
