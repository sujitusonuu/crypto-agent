"""Tells the scheduler whether a new 4h candle has closed since the agent last ran.
Standard library only, so the cloud job can decide in a second and skip the rest when nothing is due."""
import json
import os
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
SETTLE_MS = 60_000      # give Binance a minute to publish the finished candle


def last_closed_open(now_ms, step_ms):
    """Open time of the newest candle that has fully closed."""
    return ((now_ms - SETTLE_MS) // step_ms - 1) * step_ms


def is_due(now_ms, last_bar_ts, step_ms):
    return last_closed_open(now_ms, step_ms) > last_bar_ts


def main():
    with open(os.path.join(ROOT, "config.json")) as f:
        tf = json.load(f)["timeframe"]
    step = int(tf[:-1]) * {"m": 60_000, "h": 3_600_000, "d": 86_400_000}[tf[-1]]
    last = 0
    p = os.path.join(ROOT, "models", "paper_state.json")
    if os.path.exists(p):
        with open(p) as f:
            last = json.load(f).get("last_bar_ts", 0)
    due = is_due(int(time.time() * 1000), last, step) or os.environ.get("GITHUB_EVENT_NAME") == "workflow_dispatch"
    print("new candle to check" if due else "nothing new since the last check")
    out = os.environ.get("GITHUB_OUTPUT")
    if out:
        with open(out, "a") as f:
            f.write(f"due={'true' if due else 'false'}\n")


if __name__ == "__main__":
    main()
