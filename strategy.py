"""Strategy 'genome' + a realistic event-driven backtester for a basket of coins.

Rules that keep the backtest honest:
  * signals are computed on a CLOSED bar and filled at the NEXT bar's open
  * fees and slippage are charged on every fill
  * stop-loss / take-profit are checked intrabar; if both could hit in one bar, the stop is assumed first
  * no leverage: a position is never larger than its share of the portfolio
  * strategies with short=False only buy. With short=True the same rules are also used upside down, to profit from
    falling prices (paper only; in real life this needs a futures account). Shorts pay an assumed holding cost.
"""
import math
import random

import numpy as np

# ---------------------------------------------------------------------------
# Genome: every parameter the learner is allowed to change, with its range.
# ---------------------------------------------------------------------------
GENE_SPACE = {
    "mode":          ["trend", "breakout", "mean_reversion", "pullback"],
    "ema_fast":      (5, 60, int),
    "ema_slow":      (20, 250, int),
    "mom_len":       (6, 120, int),      # bars for rate-of-change
    "mom_thresh":    (-0.05, 0.20, float),
    "don_len":       (10, 120, int),     # breakout lookback
    "rsi_len":       (7, 28, int),
    "rsi_max":       (60.0, 95.0, float),  # trend/breakout: skip overbought entries
    "rsi_entry":     (15.0, 45.0, float),  # mean reversion: buy below this
    "rsi_exit":      (50.0, 85.0, float),  # mean reversion: sell above this
    "regime_filter": [True, False],      # only buy when BTC is above its long EMA
    "regime_len":    (50, 300, int),
    "atr_len":       (7, 28, int),
    "sl_atr":        (1.0, 6.0, float),  # stop-loss distance in ATRs
    "tp_atr":        (1.5, 12.0, float),
    "use_tp":        [True, False],
    "trail":         [True, False],      # trailing stop
    "max_hold":      (6, 180, int),      # bars
    "max_positions": (10, 10, int),    # no limit: every coin may be held at once, each with an equal share
    # --- extra information the agent can choose to use (v2) ---
    "vol_filter":     [True, False],     # only buy when volume is above its recent average
    "vol_len":        (10, 60, int),
    "vol_mult":       (0.8, 3.0, float),
    "htf_filter":     [True, False],     # only buy coins above their own long-term (daily-scale) trend
    "htf_days":       (10, 100, int),
    "breadth_filter": [True, False],     # only buy when enough of the basket is in an uptrend
    "breadth_min":    (0.2, 0.8, float),
    "max_atr_pct":    (0.02, 0.15, float),  # skip coins whose 4h ATR is above this % of price
    # --- market sentiment (v3): Crypto Fear & Greed Index, 0 = extreme fear, 100 = extreme greed ---
    "fng_filter":     [True, False],     # only buy while the index is inside [fng_min, fng_max]
    "fng_min":        (0, 60, int),
    "fng_max":        (40, 100, int),
    # --- direction (v4): also trade falling prices with the same rules mirrored. Fixed per agent in config.json ---
    "short":          [False, True],
}

# Values that reproduce the original (v1) behaviour, used to upgrade older saved strategies.
DEFAULTS = {"vol_filter": False, "vol_len": 20, "vol_mult": 1.0, "htf_filter": False, "htf_days": 50,
            "breadth_filter": False, "breadth_min": 0.5, "max_atr_pct": 1.0,
            "fng_filter": False, "fng_min": 0, "fng_max": 100, "short": False}


MAX_COINS = GENE_SPACE["max_positions"][1]
SHORT_COST_PER_DAY = 0.0003      # assumed futures funding paid while short (often it is received instead)


def normalize(g):
    """Fill genes missing from strategies saved by an older version (keeps their behaviour)."""
    out = dict(DEFAULTS)
    out.update(g)
    out["max_positions"] = MAX_COINS
    return out


def random_genome(rng=random):
    g = {}
    for k, spec in GENE_SPACE.items():
        if isinstance(spec, list):
            g[k] = rng.choice(spec)
        else:
            lo, hi, typ = spec
            g[k] = rng.randint(lo, hi) if typ is int else round(rng.uniform(lo, hi), 3)
    return repair(g)


def repair(g):
    if g["ema_fast"] >= g["ema_slow"]:
        g["ema_fast"], g["ema_slow"] = min(g["ema_fast"], g["ema_slow"]), max(g["ema_fast"], g["ema_slow"])
        if g["ema_fast"] == g["ema_slow"]:
            g["ema_slow"] = g["ema_fast"] + 10
    if g["rsi_exit"] <= g["rsi_entry"] + 5:
        g["rsi_exit"] = min(85.0, g["rsi_entry"] + 20)
    if g.get("fng_min", 0) > g.get("fng_max", 100):
        g["fng_min"], g["fng_max"] = g["fng_max"], g["fng_min"]
    return g


def mutate(g, rate=0.25, rng=random):
    g = normalize(g)
    for k, spec in GENE_SPACE.items():
        if rng.random() > rate:
            continue
        if isinstance(spec, list):
            g[k] = rng.choice(spec)
        else:
            lo, hi, typ = spec
            step = (hi - lo) * 0.15
            v = g[k] + rng.gauss(0, step)
            v = min(hi, max(lo, v))
            g[k] = int(round(v)) if typ is int else round(v, 3)
    return repair(g)


def crossover(a, b, rng=random):
    a, b = normalize(a), normalize(b)
    return repair({k: (a[k] if rng.random() < 0.5 else b[k]) for k in GENE_SPACE})


def describe(g):
    g = normalize(g)
    m = g["mode"]
    if m == "trend":
        entry = f"EMA{g['ema_fast']} > EMA{g['ema_slow']} and {g['mom_len']}-bar momentum > {g['mom_thresh']:.1%}"
    elif m == "breakout":
        entry = f"close breaks {g['don_len']}-bar high and momentum > {g['mom_thresh']:.1%}"
    elif m == "pullback":
        entry = (f"EMA{g['ema_fast']} > EMA{g['ema_slow']} and RSI{g['rsi_len']} dips below {g['rsi_entry']:.0f} "
                 f"(exit when RSI > {g['rsi_exit']:.0f} or trend ends)")
    else:
        entry = f"RSI{g['rsi_len']} < {g['rsi_entry']:.0f} (exit when RSI > {g['rsi_exit']:.0f})"
    parts = [f"{m.upper()}: buy when {entry}"]
    if g["vol_filter"]:
        parts.append(f"volume > {g['vol_mult']:.1f}x its {g['vol_len']}-bar average")
    if g["htf_filter"]:
        parts.append(f"coin above its {g['htf_days']}-day trend")
    if g["max_atr_pct"] < 1:
        parts.append(f"skip if volatility > {g['max_atr_pct']:.1%}")
    if g["regime_filter"]:
        parts.append(f"only while BTC > EMA{g['regime_len']}")
    if g["breadth_filter"]:
        parts.append(f"only while >= {g['breadth_min']:.0%} of coins are above EMA{g['ema_slow']}")
    if g["fng_filter"]:
        parts.append(f"only while Fear & Greed is {g['fng_min']}-{g['fng_max']}")
    if g["short"]:
        parts.append("the same rules upside down to SHORT falling coins")
    parts.append(f"stop {g['sl_atr']:.1f} ATR{' trailing' if g['trail'] else ''}")
    if g["use_tp"]:
        parts.append(f"target {g['tp_atr']:.1f} ATR")
    parts.append(f"max hold {g['max_hold']} bars; no limit on coins held ({1 / g['max_positions']:.0%} of the portfolio each)")
    return "; ".join(parts)


# ---------------------------------------------------------------------------
# Signal logic (shared by backtester and the live paper trader)
# ---------------------------------------------------------------------------
class Signals:
    """Pre-fetches the indicator arrays a genome needs so lookups are cheap."""

    def __init__(self, g, ds):
        from data import bars_per_day
        g = normalize(g)
        self.g, self.ds = g, ds
        self.I = {}
        htf_n = max(2, int(g["htf_days"] * bars_per_day(ds.timeframe)))
        for s in ds.symbols:
            d = {
                "atr": ds.ind(s, "atr", g["atr_len"]),
                "rsi": ds.ind(s, "rsi", g["rsi_len"]),
                "roc": ds.ind(s, "roc", g["mom_len"]),
                "ema_f": ds.ind(s, "ema", g["ema_fast"]),
                "ema_s": ds.ind(s, "ema", g["ema_slow"]),
            }
            if g["mode"] == "breakout":
                d["donhi"] = ds.ind(s, "donhi", g["don_len"])
                d["donlo"] = ds.ind(s, "donlo", g["don_len"])
            if g["vol_filter"]:
                d["volr"] = ds.ind(s, "volratio", g["vol_len"])
            if g["htf_filter"]:
                d["htf"] = ds.ind(s, "ema", htf_n)
            self.I[s] = d
        rs = ds.regime_symbol
        self.reg_c = ds.c[rs]
        self.reg_e = ds.ind(rs, "ema", g["regime_len"])
        self.breadth = ds.breadth(g["ema_slow"]) if g["breadth_filter"] else None
        self.fng = getattr(ds, "ext", {}).get("fng") if g["fng_filter"] else None

        self.sides = (1, -1) if g["short"] else (1,)

    # side = 1: buy and profit from rising prices.  side = -1: short, every rule mirrored.
    def regime_ok(self, t, side=1):
        if self.breadth is not None:
            b = self.breadth[t] if side > 0 else 1 - self.breadth[t]
            if not (b >= self.g["breadth_min"]):
                return False
        if self.fng is not None:
            v = self.fng[t] if side > 0 else 100 - self.fng[t]
            if v == v and not (self.g["fng_min"] <= v <= self.g["fng_max"]):   # missing data = no filter
                return False
        if not self.g["regime_filter"]:
            return True
        c, e = self.reg_c[t], self.reg_e[t]
        return not (math.isnan(c) or math.isnan(e)) and (c > e if side > 0 else c < e)

    def entry_score(self, s, t, side=1):
        """Return a ranking score if symbol s should be bought (side 1) or shorted (side -1) at close of bar t, else None."""
        g, d, c = self.g, self.I[s], self.ds.c[s][t]
        rsi, roc = d["rsi"][t], d["roc"][t]
        if math.isnan(c) or math.isnan(rsi) or math.isnan(roc) or math.isnan(d["atr"][t]):
            return None
        if side < 0:
            rsi, roc = 100 - rsi, -roc
        above = (lambda a, b: a > b) if side > 0 else (lambda a, b: a < b)     # False if either is missing
        # extra filters shared by every style
        if d["atr"][t] / c > g["max_atr_pct"]:
            return None
        if g["vol_filter"] and not (d["volr"][t] >= g["vol_mult"]):
            return None
        if g["htf_filter"] and not above(c, d["htf"][t]):
            return None
        m = g["mode"]
        if m == "trend":
            return roc if above(d["ema_f"][t], d["ema_s"][t]) and roc > g["mom_thresh"] and rsi < g["rsi_max"] else None
        if m == "breakout":
            edge = d["donhi"][t] if side > 0 else d["donlo"][t]
            return roc if above(c, edge) and roc > g["mom_thresh"] and rsi < g["rsi_max"] else None
        if m == "pullback":
            return roc if above(d["ema_f"][t], d["ema_s"][t]) and rsi < g["rsi_entry"] else None
        return -rsi if rsi < g["rsi_entry"] else None      # mean reversion

    def exit_signal(self, s, t, side=1):
        g, d, c = self.g, self.I[s], self.ds.c[s][t]
        if math.isnan(c):
            return False
        below = (lambda a, b: a < b) if side > 0 else (lambda a, b: a > b)
        rsi = d["rsi"][t] if side > 0 else 100 - d["rsi"][t]
        m = g["mode"]
        if m == "trend":
            return below(d["ema_f"][t], d["ema_s"][t])
        if m == "breakout":
            return below(c, d["ema_s"][t])
        if m == "pullback":
            return rsi > g["rsi_exit"] or below(d["ema_f"][t], d["ema_s"][t])
        return rsi > g["rsi_exit"]

    def arrays(self, start, end, side=1):
        """entry_score, exit_signal and regime_ok for every bar at once (NaN score = no entry).
        Used by the backtester for speed; tests.py checks it against the one-bar versions the paper trader uses."""
        g, ds = self.g, self.ds
        cut = slice(start, end)
        m = g["mode"]
        above, below = (np.greater, np.less) if side > 0 else (np.less, np.greater)
        score, exits = {}, {}
        with np.errstate(invalid="ignore", divide="ignore"):
            for s in ds.symbols:
                d, c = {k: v[cut] for k, v in self.I[s].items()}, ds.c[s][cut]
                rsi, roc, atr = d["rsi"], d["roc"], d["atr"]
                if side < 0:
                    rsi, roc = 100 - rsi, -roc
                ok = ~(np.isnan(c) | np.isnan(rsi) | np.isnan(roc) | np.isnan(atr)) & ~(atr / c > g["max_atr_pct"])
                if g["vol_filter"]:
                    ok &= d["volr"] >= g["vol_mult"]
                if g["htf_filter"]:
                    ok &= above(c, d["htf"])
                rank = roc
                if m == "trend":
                    ok &= above(d["ema_f"], d["ema_s"]) & (roc > g["mom_thresh"]) & (rsi < g["rsi_max"])
                    out = below(d["ema_f"], d["ema_s"])
                elif m == "breakout":
                    ok &= above(c, d["donhi" if side > 0 else "donlo"]) & (roc > g["mom_thresh"]) & (rsi < g["rsi_max"])
                    out = below(c, d["ema_s"])
                elif m == "pullback":
                    ok &= above(d["ema_f"], d["ema_s"]) & (rsi < g["rsi_entry"])
                    out = (rsi > g["rsi_exit"]) | below(d["ema_f"], d["ema_s"])
                else:
                    ok &= rsi < g["rsi_entry"]
                    out, rank = rsi > g["rsi_exit"], -rsi
                score[s] = np.where(ok, rank, np.nan)
                exits[s] = out & ~np.isnan(c)
            good = np.ones(end - start, bool)
            if self.breadth is not None:
                b = self.breadth[cut]
                good &= (b if side > 0 else 1 - b) >= g["breadth_min"]
            if self.fng is not None:
                v = self.fng[cut] if side > 0 else 100 - self.fng[cut]
                good &= np.isnan(v) | ((v >= g["fng_min"]) & (v <= g["fng_max"]))
            if g["regime_filter"]:
                good &= above(self.reg_c[cut], self.reg_e[cut])
        return score, exits, good


def position_value(p, price):
    """What a position is worth at this price, before the closing fee."""
    if p.get("side", 1) > 0:
        return p["qty"] * price
    return max(0.0, p["qty"] * (2 * p["entry"] - price) - p.get("held_cost", 0.0))


def closing_value(p, price, fee):
    """Cash received when a position is closed at this price."""
    return max(0.0, position_value(p, price) - p["qty"] * price * fee)


# ---------------------------------------------------------------------------
# Backtester
# ---------------------------------------------------------------------------
def _lists(ds):
    """Price arrays as plain lists (much faster to read one value at a time than numpy)."""
    v = ds._cache.get("*lists")
    if v is None:
        v = tuple({s: a[s].tolist() for s in ds.symbols} for a in (ds.o, ds.h, ds.l, ds.c))
        ds._cache["*lists"] = v
    return v


def backtest(g, ds, start, end, capital=10_000.0, fee=0.001, slip=0.0005, record=False, sig=None):
    from data import bars_per_day
    g = normalize(g)
    sig = sig or Signals(g, ds)
    syms = ds.symbols
    O, H, L, C = _lists(ds)
    short_cost = SHORT_COST_PER_DAY / bars_per_day(ds.timeframe)
    entries = np.zeros(end - start, bool)
    score, exits = {}, {}                                      # (side, coin) -> value for every bar
    for side in sig.sides:
        sc, ex, market_ok = sig.arrays(start, end, side)       # same rules as entry_score / exit_signal / regime_ok
        for s in syms:
            v = np.where(market_ok, sc[s], np.nan)
            entries |= ~np.isnan(v)
            score[side, s], exits[side, s] = v.tolist(), ex[s].tolist()
    entries = entries.tolist()
    atr_of = {s: sig.I[s]["atr"][start - 1:end].tolist() if start else [math.nan] + sig.I[s]["atr"][:end].tolist() for s in syms}
    max_pos, max_hold, sl_atr, tp_atr, use_tp, trail = (g[k] for k in ("max_positions", "max_hold", "sl_atr", "tp_atr", "use_tp", "trail"))
    cash = capital
    pos = {}                 # sym -> dict(side, qty, entry, stop, tp, held, cost, held_cost, t_in)
    pend_in, pend_out = [], set()
    eq = np.empty(end - start)
    trades = []              # (sym, t_in, t_out, entry_px, exit_px, pnl, ret, reason, side)
    last_px = {}

    def close_pos(s, px, t, reason):
        nonlocal cash
        p = pos.pop(s)
        px *= 1 - slip * p["side"]
        proceeds = closing_value(p, px, fee)
        cash += proceeds
        pnl = proceeds - p["cost"]
        trades.append((s, p["t_in"], t, p["entry"], px, pnl, pnl / p["cost"], reason, p["side"]))

    for k, t in enumerate(range(start, end)):
        if not pos and not pend_in:          # nothing held and nothing ordered: only look for entries
            value = eq[k] = cash
            if not entries[k] or t >= end - 1:
                continue
        else:
            # 1) fill orders decided at previous close, at this bar's open
            for s in list(pend_out):
                if s in pos and O[s][t] == O[s][t]:
                    close_pos(s, O[s][t], t, "signal")
            pend_out.clear()
            for s, side, alloc in pend_in:
                o = O[s][t]
                if s in pos or o != o:
                    continue
                alloc = min(alloc, cash)
                if alloc < 10:
                    continue
                px = o * (1 + slip * side)
                atr = atr_of[s][k]           # ATR of the previous bar
                cash -= alloc
                pos[s] = dict(side=side, qty=alloc * (1 - fee) / px, entry=px, cost=alloc, held=0, held_cost=0.0, t_in=t,
                              stop=px - side * sl_atr * atr, tp=px + side * tp_atr * atr)
            pend_in = []

            # 2) intrabar stop-loss / take-profit
            for s in list(pos):
                p, o, h, l = pos[s], O[s][t], H[s][t], L[s][t]
                if l != l:
                    continue
                if p["side"] > 0:
                    if l <= p["stop"]:
                        close_pos(s, min(o, p["stop"]), t, "stop")
                    elif use_tp and h >= p["tp"]:
                        close_pos(s, max(o, p["tp"]), t, "target")
                else:
                    if h >= p["stop"]:
                        close_pos(s, max(o, p["stop"]), t, "stop")
                    elif use_tp and l <= p["tp"]:
                        close_pos(s, min(o, p["tp"]), t, "target")

            # 3) trailing stop, holding time, mark-to-market
            value = cash
            for s, p in pos.items():
                c = C[s][t]
                if c == c:
                    last_px[s] = c
                    if trail:
                        away = sl_atr * atr_of[s][k + 1]
                        p["stop"] = max(p["stop"], c - away) if p["side"] > 0 else min(p["stop"], c + away)
                p["held"] += 1
                now = last_px.get(s, p["entry"])
                if p["side"] < 0:
                    p["held_cost"] += p["qty"] * now * short_cost
                value += position_value(p, now)
            eq[k] = value

            # 4) decide orders at this close (to be filled next bar)
            if t >= end - 1:
                continue
            for s, p in pos.items():
                if p["held"] >= max_hold or exits[p["side"], s][k]:
                    pend_out.add(s)
        slots = max_pos - (len(pos) - len(pend_out))
        if slots > 0 and entries[k]:
            cands = [(score[side, s][k], s, side) for side in sig.sides for s in syms
                     if s not in pos and score[side, s][k] == score[side, s][k]]
            cands.sort(reverse=True)
            alloc = value / max_pos
            pend_in = [(s, side, alloc) for _, s, side in cands[:slots]]

    # liquidate at the end so every trade is counted
    for s in list(pos):
        close_pos(s, last_px.get(s, pos[s]["entry"]), end - 1, "end")
    eq[-1] = cash
    return metrics(eq, trades, ds, capital, record, start)


def metrics(eq, trades, ds, capital, record=False, start=0):
    from data import bars_per_day
    bpy = bars_per_day(ds.timeframe) * 365
    rets = np.diff(eq) / eq[:-1] if len(eq) > 1 else np.array([0.0])
    sd = rets.std()
    sharpe = float(rets.mean() / sd * math.sqrt(bpy)) if sd > 0 else 0.0
    peak = np.maximum.accumulate(eq)
    mdd = float(((peak - eq) / peak).max()) if len(eq) else 0.0
    total = float(eq[-1] / capital - 1)
    years = max(len(eq) / bpy, 1e-9)
    cagr = float((eq[-1] / capital) ** (1 / years) - 1) if eq[-1] > 0 else -1.0
    pnls = [t[5] for t in trades]
    wins = [p for p in pnls if p > 0]
    losses = [-p for p in pnls if p <= 0]
    n = len(pnls)
    m = {
        "total_return": total, "cagr": cagr, "sharpe": sharpe, "max_drawdown": mdd,
        "trades": n,
        "win_rate": len(wins) / n if n else 0.0,
        "profit_factor": (sum(wins) / sum(losses)) if losses and sum(losses) > 0 else (99.0 if wins else 0.0),
        "avg_win": float(np.mean([t[6] for t in trades if t[5] > 0])) if wins else 0.0,
        "avg_loss": float(np.mean([t[6] for t in trades if t[5] <= 0])) if losses else 0.0,
        "final_equity": float(eq[-1]),
    }
    # share of 7-day windows with at least one buy: high = trades steadily, not only in bull markets
    wk = max(1, int(bars_per_day(ds.timeframe) * 7))
    weeks = max(1, len(eq) // wk)
    m["active_weeks"] = len({min((t[1] - start) // wk, weeks - 1) for t in trades}) / weeks
    if record:
        m["equity"] = eq
        m["trade_list"] = trades
    return m


def fitness(m, min_trades, win_w, dd_cap, min_active_weeks=0):
    """What the learner maximises. Rewards risk-adjusted profit AND win rate,
    but a high win rate cannot hide losses: losing strategies are penalised hard."""
    if m["trades"] < min_trades:
        return -5.0 + m["trades"] / max(min_trades, 1)   # gentle slope toward enough trades
    score = m["sharpe"]
    score += win_w * (m["win_rate"] - 0.5) * 2          # +/-1 at 100% / 0% win rate (x weight)
    if m["profit_factor"] < 1.0:
        score -= 1.0 + (1.0 - m["profit_factor"]) * 3
    if m["max_drawdown"] > dd_cap:
        score -= 5 * (m["max_drawdown"] - dd_cap)
    if m.get("active_weeks", 1) < min_active_weeks:      # long silent spells are penalised
        score -= 5 * (min_active_weeks - m["active_weeks"])
    return float(score)
