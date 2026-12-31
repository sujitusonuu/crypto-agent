"""Explains, in plain words, why the agent is or is not buying right now, and how punctual its checks are.
Uses the same indicator values as the trader; tests.py checks that both always agree."""
import csv
import math
import os
from datetime import datetime, timezone

from profile_paths import LOG_DIR
from strategy import Signals

ROOT = os.path.dirname(os.path.abspath(__file__))
CHECKS = os.path.join(LOG_DIR, "checks.csv")


def _p(x):
    return f"{x:,.0f}" if x >= 1000 else f"{x:,.2f}" if x >= 10 else f"{x:.4g}"


def explain(g, ds, t=None, sig=None):
    """Returns {"market": [checks], "coins": [{coin, side, checks}]}; a check is {name, ok, detail, side}.
    side is 1 for buying and -1 for shorting. If the strategy does both, each coin shows its closer direction."""
    sig = sig or Signals(g, ds)
    g = sig.g
    t = ds.n - 1 if t is None else t
    both = len(sig.sides) > 1

    def market_rules(side):
        ck = lambda name, ok, detail: {"name": (("Buying: " if side > 0 else "Shorting: ") + name) if both else name,
                                       "ok": bool(ok), "detail": detail, "side": side}
        out = []
        if sig.breadth is not None:
            b = sig.breadth[t] if side > 0 else 1 - sig.breadth[t]
            out.append(ck("enough coins rising" if side > 0 else "enough coins falling", b >= g["breadth_min"],
                          f"{b:.0%} of coins, needs {g['breadth_min']:.0%}"))
        if sig.fng is not None:
            v = sig.fng[t]
            lo, hi = (g["fng_min"], g["fng_max"]) if side > 0 else (100 - g["fng_max"], 100 - g["fng_min"])
            out.append(ck("market mood in range", v != v or lo <= v <= hi,
                          "no data" if v != v else f"Fear & Greed {v:.0f}, needs {lo}-{hi}"))
        if g["regime_filter"]:
            c, e = sig.reg_c[t], sig.reg_e[t]
            out.append(ck("BTC in an uptrend" if side > 0 else "BTC in a downtrend", c > e if side > 0 else c < e,
                          f"BTC {_p(c)} vs trend line {_p(e)} ({c / e - 1:+.1%})"))
        if not both:
            for m in out:
                m["name"] = m["name"][0].upper() + m["name"][1:]
        return out

    def coin_rules(s, side):
        ck = lambda name, ok, detail: {"name": name, "ok": bool(ok), "detail": detail, "side": side}
        d, c = sig.I[s], ds.c[s][t]
        rsi, roc, atr = d["rsi"][t], d["roc"][t], d["atr"][t]
        if any(math.isnan(x) for x in (c, rsi, roc, atr)):
            return [ck("Price data", False, "missing")]
        up = side > 0
        beyond = (lambda a, b: a > b) if up else (lambda a, b: a < b)
        word = "above" if up else "below"
        k, m = [], g["mode"]
        if m in ("trend", "pullback"):
            k.append(ck("Trend", beyond(d["ema_f"][t], d["ema_s"][t]),
                        f"EMA{g['ema_fast']} {_p(d['ema_f'][t])}, needs {word} EMA{g['ema_slow']} {_p(d['ema_s'][t])}"))
        if m == "breakout":
            edge = d["donhi"][t] if up else d["donlo"][t]
            k.append(ck("New high or low" if both else "New high", beyond(c, edge),
                        f"{_p(c)}, needs {word} {_p(edge)} ({edge / c - 1:+.1%} away)"))
        if m in ("trend", "breakout"):
            k.append(ck("Momentum", roc > g["mom_thresh"] if up else -roc > g["mom_thresh"],
                        f"{roc:+.1%}, needs {word} {g['mom_thresh'] * side:+.1%}"))
            lim = g["rsi_max"] if up else 100 - g["rsi_max"]
            k.append(ck("Not overstretched" if both else "Not overbought", rsi < lim if up else 100 - rsi < g["rsi_max"],
                        f"RSI {rsi:.0f}, needs {'below' if up else 'above'} {lim:.0f}"))
        else:
            lim = g["rsi_entry"] if up else 100 - g["rsi_entry"]
            k.append(ck("Dip or spike" if both else "Dip", rsi < lim if up else 100 - rsi < g["rsi_entry"], f"RSI {rsi:.0f}, needs {'below' if up else 'above'} {lim:.0f}"))
        if g["vol_filter"]:
            k.append(ck("Volume", d["volr"][t] >= g["vol_mult"], f"{d['volr'][t]:.1f}x average, needs {g['vol_mult']:.1f}x"))
        if g["htf_filter"]:
            k.append(ck("Own long-term trend", beyond(c, d["htf"][t]), f"{c / d['htf'][t] - 1:+.1%} vs its {g['htf_days']}-day trend"))
        if g["max_atr_pct"] < 1:
            k.append(ck("Calm enough", not atr / c > g["max_atr_pct"], f"volatility {atr / c:.2%}, limit {g['max_atr_pct']:.2%}"))
        return k

    market = [m for side in sig.sides for m in market_rules(side)]
    allowed = {side: all(m["ok"] for m in market if m["side"] == side) for side in sig.sides}
    coins = []
    for s in ds.symbols:
        # show the direction that is allowed right now and closest to a trade
        best = max(((side, coin_rules(s, side)) for side in sig.sides),
                   key=lambda x: (allowed[x[0]] and all(k["ok"] for k in x[1]), allowed[x[0]], sum(k["ok"] for k in x[1])))
        c = ds.c[s][t]
        coins.append({"coin": s, "price": None if math.isnan(c) else float(c), "side": best[0], "checks": best[1]})
    return {"market": market, "coins": coins, "both": both, "allowed": {str(k): v for k, v in allowed.items()}}


def headline(ex, held=()):
    """One plain sentence for Telegram and the dashboard. Coins that are already held are not announced again."""
    ok = {int(k): v for k, v in ex["allowed"].items()}
    ready = [(c["coin"], c["side"]) for c in ex["coins"] if ok[c["side"]] and c["coin"] not in held and all(k["ok"] for k in c["checks"])]
    if ready:
        return "These coins meet every rule: " + ", ".join(c + (" (short)" if d < 0 else "") for c, d in ready)
    if not any(ok.values()):
        bad = [m for m in ex["market"] if not m["ok"]]
        return ("Not trading yet, " if ex["both"] else "Not buying yet, ") + "a market rule is not met: " + "; ".join(f"{m['name']} ({m['detail']})" for m in bad)
    if ex["both"]:
        way = "both directions are" if all(ok.values()) else "buying is" if ok[1] else "shorting is"
        return f"By the market rules {way} allowed now, waiting for a coin to meet every rule"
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
