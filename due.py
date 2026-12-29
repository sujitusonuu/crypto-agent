"""The agent's clock. Standard library only, so the cloud job can decide in a second whether there is work to do.

GitHub starts only a small part of the scheduled runs, so the agent does not rely on them. After every run it starts
candle-timer (.github/workflows/timer.yml), which waits without using a machine and wakes the agent shortly
before the next 4h candle closes. The normal schedule stays as a backup that restarts the clock if it ever stops.

  python due.py           is there work now, or a candle that closes within minutes? (writes due=true/false)
  python due.py --wait    sleep until that candle is ready
  python due.py --next    which timer to start next: wait-long or wait-short
  python due.py --alert   Telegram message about a failed run (about once per candle)
"""
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
MIN = 60_000
SETTLE_MS = MIN                 # give Binance a minute to publish the finished candle
MAX_WAIT_MS = 25 * MIN          # a run that starts this close to the next candle prepares and waits for it
LONG_MS = 225 * MIN             # wait timer of the GitHub environment "wait-long"
SHORT_MS = 20 * MIN             # wait timer of the GitHub environment "wait-short"


def last_closed_open(now_ms, step_ms):
    """Open time of the newest candle that has fully closed."""
    return ((now_ms - SETTLE_MS) // step_ms - 1) * step_ms


def is_due(now_ms, last_bar_ts, step_ms):
    return last_closed_open(now_ms, step_ms) > last_bar_ts


def until_ready(now_ms, step_ms):
    """Milliseconds until the next candle can be read."""
    return step_ms - (now_ms - SETTLE_MS) % step_ms


def wait_ms(now_ms, last_bar_ts, step_ms):
    """How long to wait for a candle that is about to close: 0 = nothing to wait for."""
    w = until_ready(now_ms, step_ms)
    return 0 if is_due(now_ms, last_bar_ts, step_ms) or w > MAX_WAIT_MS else w


def next_timer(now_ms, last_bar_ts, step_ms):
    """The long timer must end before the next candle is ready; otherwise (or after a failed run) use short ones."""
    if is_due(now_ms, last_bar_ts, step_ms) or until_ready(now_ms, step_ms) < LONG_MS + 2 * MIN:
        return "wait-short"
    return "wait-long"


def agents(cfg):
    return ["", *cfg.get("profiles", {})]


def oldest_bar(cfg, root=ROOT):
    """Newest candle that EVERY agent has processed."""
    out = []
    for name in agents(cfg):
        p = os.path.join(root, "models", name, "paper_state.json")
        last = 0
        if os.path.exists(p):
            with open(p) as f:
                last = json.load(f).get("last_bar_ts", 0)
        out.append(last)
    return min(out)


def main(argv):
    with open(os.path.join(ROOT, "config.json")) as f:
        cfg = json.load(f)
    tf = cfg["timeframe"]
    step = int(tf[:-1]) * {"m": MIN, "h": 60 * MIN, "d": 1440 * MIN}[tf[-1]]
    last, now = oldest_bar(cfg), int(time.time() * 1000)
    # the "Run workflow" button always runs at once; the timer and the schedule run only when there is work
    button = os.environ.get("GITHUB_EVENT_NAME") == "workflow_dispatch" and os.environ.get("TIMER") != "true"

    if "--next" in argv:
        print(next_timer(now, last, step))
    elif "--wait" in argv:
        w = 0 if button else wait_ms(now, last, step) / 1000
        if w:
            print(f"ready - the candle closes soon, waiting {w / 60:.0f} min", flush=True)
            time.sleep(w + 1)
    elif "--alert" in argv:
        if button or (now % step) < 20 * MIN:
            import notify
            url = f"{os.environ.get('GITHUB_SERVER_URL', '')}/{os.environ.get('GITHUB_REPOSITORY', '')}/actions/runs/{os.environ.get('GITHUB_RUN_ID', '')}"
            notify.send(f"⚠️ <b>An agent run failed</b>\nIt is tried again about every 20 minutes. Trades of the failed part were not made.\n{url}")
    else:
        due = button or is_due(now, last, step) or wait_ms(now, last, step) > 0
        print("there is a candle to check" if due else "nothing new since the last check")
        out = os.environ.get("GITHUB_OUTPUT")
        if out:
            with open(out, "a") as f:
                f.write(f"due={'true' if due else 'false'}\n")


if __name__ == "__main__":
    main(sys.argv[1:])
