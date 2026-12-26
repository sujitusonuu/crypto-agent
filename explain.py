"""Explains, in plain words, why the agent is or is not buying right now, and how punctual its checks are.
Uses the same indicator values as the trader; tests.py checks that both always agree."""
import csv
import math
import os
from datetime import datetime, timezone

from strategy import Signals

ROOT = os.path.dirname(os.path.abspath(__file__))
CHECKS = os.path.join(ROOT, "logs", "checks.csv")


def _p(x):
    return f"{x:,.0f}" if x >= 1000 else f"{x:,.2f}" if x >= 10 else f"{x:.4g}"


def explain(g, ds, t=None, sig=None):
    """Returns {"market": [checks], "coins": [{coin, checks}]}; a check is {name, ok, detail}."""
    sig = sig or Signals(g, ds)
    g = sig.g
    t = ds.n - 1 if t is None else t
    ck = lambda name, ok, detail: {"name": name, "ok": bool(ok), "detail": detail}
    market = []
    if sig.breadth is not None:
        b = sig.breadth[t]
        market.append(ck("Enough coins rising", b >= g["breadth_min"], f"{b:.0%} of coins, needs {g['breadth_min']:.0%}"))
    if sig.fng is not None:
        v = sig.fng[t]
        market.append(ck("Market mood in range", v != v or g["fng_min"] <= v <= g["fng_max"],
                         "no data" if v != v else f"Fear & Greed {v:.0f}, needs {g['fng_min']}-{g['fng_max']}"))
    if g["regime_filter"]:
        c, e = sig.reg_c[t], sig.reg_e[t]
        market.append(ck("BTC in an uptrend", c > e, f"BTC {_p(c)} vs trend line {_p(e)} ({c / e - 1:+.1%})"))
    coins = []
    for s in ds.symbols:
        d, c = sig.I[s], ds.c[s][t]
        rsi, roc, atr = d["rsi"][t], d["roc"][t], d["atr"][t]
        if any(math.isnan(x) for x in (c, rsi, roc, atr)):
            coins.append({"coin": s, "price": None, "checks": [ck("Price data", False, "missing")]})
            continue
        k = []
        m = g["mode"]
        if m in ("trend", "pullback"):
            k.append(ck("Uptrend", d["ema_f"][t] > d["ema_s"][t] and not math.isnan(d["ema_s"][t]),
                        f"EMA{g['ema_fast']} {_p(d['ema_f'][t])} vs EMA{g['ema_slow']} {_p(d['ema_s'][t])}"))
        if m == "breakout":
            k.append(ck("New high", c > d["donhi"][t], f"{_p(c)}, needs above {_p(d['donhi'][t])} ({d['donhi'][t] / c - 1:+.1%} away)"))
        if m in ("trend", "breakout"):
            k.append(ck("Momentum", roc > g["mom_thresh"], f"{roc:+.1%}, needs above {g['mom_thresh']:+.1%}"))
            k.append(ck("Not overbought", rsi < g["rsi_max"], f"RSI {rsi:.0f}, limit {g['rsi_max']:.0f}"))
        else:
            k.append(ck("Dip", rsi < g["rsi_entry"], f"RSI {rsi:.0f}, needs below {g['rsi_entry']:.0f}"))
        if g["vol_filter"]:
            k.append(ck("Volume", d["volr"][t] >= g["vol_mult"], f"{d['volr'][t]:.1f}x average, needs {g['vol_mult']:.1f}x"))
        if g["htf_filter"]:
            k.append(ck("Own long-term trend", c > d["htf"][t], f"{c / d['htf'][t] - 1:+.1%} vs its {g['htf_days']}-day trend"))
        if g["max_atr_pct"] < 1:
            k.append(ck("Calm enough", atr / c <= g["max_atr_pct"], f"volatility {atr / c:.1%}, limit {g['max_atr_pct']:.1%}"))
        coins.append({"coin": s, "price": float(c), "checks": k})
    return {"market": market, "coins": coins}


def headline(ex):
    """One plain sentence for Telegram and the dashboard."""
    bad = [m for m in ex["market"] if not m["ok"]]
    if bad:
        return "Not buying yet, a market rule is not met: " + "; ".join(f"{m['name']} ({m['detail']})" for m in bad)
    ready = [c["coin"] for c in ex["coins"] if all(k["ok"] for k in c["checks"])]
    if ready:
        return "Market is OK and these coins meet every rule: " + ", ".join(ready)
    return "Market is OK, waiting for a coin to meet every rule"


def log_check(bar_ts, step_ms, now_ms):
    """Remember when each candle was checked, to measure punctuality."""
    os.makedirs(os.path.dirname(CHECKS), exist_ok=True)
    new = not os.path.exists(CHECKS)
    with open(CHECKS, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["bar_ts", "checked_utc", "delay_min"])
        w.writerow([bar_ts, datetime.fromtimestamp(now_ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M"),
                    round((now_ms - bar_ts - step_ms) / 60000)])


def punctuality(now_ms, step_ms, days=7):
    """Share of candles checked and typical delay over the last "days" (or since logging began)."""
    if not os.path.exists(CHECKS):
        return None
    with open(CHECKS, newline="") as f:
        rows = [(int(r["bar_ts"]), int(r["delay_min"])) for r in csv.DictReader(f)]
    newest = (now_ms // step_ms - 1) * step_ms
    first = max(newest - days * 86_400_000 + step_ms, min(r[0] for r in rows)) if rows else newest
    rows = [r for r in rows if r[0] >= first]
    if not rows:
        return {"checked": 0, "total": int((newest - first) // step_ms + 1), "delay_min": None}
    d = sorted(r[1] for r in rows)
    total = max(int((newest - first) // step_ms + 1), len({r[0] for r in rows}))
    return {"checked": len({r[0] for r in rows}), "total": total, "delay_min": d[len(d) // 2]}
