"""Paper trader: runs the current champion strategy on live Binance prices with virtual money.

Each step (called once per closed candle):
  1. manage open positions: stop-loss / take-profit hit during the last candle? trail stops
  2. exit on signals or max holding time
  3. enter new positions ranked by the strategy's score (buy; or short, if the strategy also trades falling prices)
  4. self-review: if live results of the current champion degrade, ask for early re-learning
Uses the SAME Signals class as the backtester, so live and backtest logic cannot drift apart.
"""
import csv
import os

import numpy as np

import ledger
import market
import notify
from data import bars_per_day
from learner import CHAMPION, LOG_DIR, MODEL_DIR, journal, load_json, now_iso, save_json
from strategy import SHORT_COST_PER_DAY, Signals, closing_value, position_value

STATE = os.path.join(MODEL_DIR, "paper_state.json")
TRADES = os.path.join(LOG_DIR, "paper_trades.csv")
EQUITY = os.path.join(LOG_DIR, "paper_equity.csv")


def _append_csv(path, row, header):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(header)
        w.writerow(row)


def load_state(cfg):
    return load_json(STATE, {"cash": cfg["starting_capital"], "positions": {}, "last_bar_ts": 0,
                             "started": now_iso(), "champion_since": None})


def step(ds, cfg, live_prices=None):
    """Process the latest closed candle. Returns a dict describing what happened."""
    champ = load_json(CHAMPION, None)
    if not champ:
        return {"status": "no_strategy", "msg": "No champion strategy yet - run: python agent.py learn"}
    from strategy import normalize
    g = normalize(champ["genome"])
    st = load_state(cfg)
    hours_per_bar = 24 / bars_per_day(cfg["timeframe"])
    t = ds.n - 1
    bar_ts = int(ds.ts[t])
    if bar_ts <= st["last_bar_ts"]:
        return {"status": "waiting", "msg": f"candle {ds.date(t)} already processed"}

    fee, slip = cfg["fee_rate"], cfg["slippage"]
    sig = Signals(g, ds)
    live_prices = live_prices or {}
    px_now = lambda s: live_prices.get(s) or float(ds.c[s][t])
    events, alerts = [], []      # alerts go out after the state is saved, so a crash never announces a trade that did not happen
    if st.get("champion_since") != champ["promoted_at"]:
        st["champion_since"] = champ["promoted_at"]
        events.append(f"now trading champion promoted {champ['promoted_at']}")

    short_cost = SHORT_COST_PER_DAY / bars_per_day(cfg["timeframe"])
    portfolio = lambda: st["cash"] + sum(position_value(p, px_now(s)) for s, p in st["positions"].items())

    def close(s, px, reason):
        p = st["positions"].pop(s)
        side = p.get("side", 1)
        px *= 1 - slip * side
        proceeds = closing_value(p, px, fee)
        st["cash"] += proceeds
        pnl = proceeds - p["cost"]
        word = "SELL" if side > 0 else "CLOSE SHORT"
        _append_csv(TRADES, [p["opened"], now_iso(), s, "LONG" if side > 0 else "SHORT", round(p["entry"], 8), round(px, 8),
                             round(p["qty"], 8), round(pnl, 2), round(pnl / p["cost"], 4), reason, champ["promoted_at"]],
                    ["opened", "closed", "symbol", "side", "entry", "exit", "qty", "pnl", "return", "reason", "champion"])
        events.append(f"{word} {s} @ {px:.6g} ({reason}) pnl {pnl:+.2f}")
        row = ledger.close_signal(s, px, reason, pnl, pnl / p["cost"], p["held"] * hours_per_bar)
        coin_rec, all_rec = ledger.coin_line(s)
        icon = {"target": "✅", "stop": "🛑"}.get(reason, "🔴")
        alerts.append(f"{icon} <b>{word} {s}</b> - {row['result']}\n"
                    f"Entry {ledger._fmt_px(p['entry'])} → Exit {ledger._fmt_px(px)}\n"
                    f"Profit: <b>{pnl / p['cost']:+.2%}</b>, held {p['held'] * hours_per_bar:.0f}h\n\n"
                    f"{coin_rec}\n{all_rec}\n\n<i>Paper trading - not financial advice.</i>")

    def age(s, p, i):
        """One more candle held: trail the stop, count the candle, charge the cost of holding a short."""
        c, side = float(ds.c[s][i]), p.get("side", 1)
        if c == c:
            if g["trail"]:
                away = g["sl_atr"] * float(sig.I[s]["atr"][i])
                p["stop"] = max(p["stop"], c - away) if side > 0 else min(p["stop"], c + away)
            if side < 0:
                p["held_cost"] = p.get("held_cost", 0.0) + p["qty"] * c * short_cost
        p["held"] += 1

    # 1) stops / targets touched during every candle since the last run (catches up if runs were skipped)
    if st["last_bar_ts"]:
        first = int(np.searchsorted(ds.ts, st["last_bar_ts"], side="right"))
        bars = list(range(max(first, t - 60), t + 1))
    else:
        bars = [t]
    for i in bars:
        bts = int(ds.ts[i])
        for s in list(st["positions"]):
            p = st["positions"][s]
            if bts <= p["opened_ts"]:
                continue
            o, h, l = ds.o[s][i], ds.h[s][i], ds.l[s][i]
            if l != l:  # NaN
                continue
            o = o if o == o else p["stop"]
            if p.get("side", 1) > 0:
                if l <= p["stop"]:
                    close(s, min(o, p["stop"]), "stop")      # a gap beyond the stop fills at the open
                elif g["use_tp"] and h >= p["tp"]:
                    close(s, max(o, p["tp"]), "target")
            else:
                if h >= p["stop"]:
                    close(s, max(o, p["stop"]), "stop")
                elif g["use_tp"] and l <= p["tp"]:
                    close(s, min(o, p["tp"]), "target")
        if i < t:  # a skipped candle: as if the agent had run then
            for s, p in st["positions"].items():
                if bts > p["opened_ts"]:
                    age(s, p, i)
    if len(bars) > 1:
        events.append(f"caught up on {len(bars) - 1} missed candle(s)")

    # 2) trail, age, signal exits
    just_sold = set()       # not opened again in the same step (same as the backtest)
    for s in list(st["positions"]):
        p = st["positions"][s]
        age(s, p, t)
        if p["held"] >= g["max_hold"] or sig.exit_signal(s, t, p.get("side", 1)):
            close(s, px_now(s), "max_hold" if p["held"] >= g["max_hold"] else "signal")
            just_sold.add(s)

    # 3) entries
    equity = portfolio()
    slots = g["max_positions"] - len(st["positions"])
    cands = []
    for side in sig.sides:
        if slots > 0 and sig.regime_ok(t, side):
            for s in ds.symbols:
                sc = None if s in st["positions"] or s in just_sold else sig.entry_score(s, t, side)
                if sc is not None:
                    cands.append((sc, s, side))
    opened = 0
    for sc, s, side in sorted(cands, reverse=True):
        if opened >= slots:
            break
        bad = market.risk_headlines(s) if side > 0 and cfg.get("news_veto", True) else []
        if bad:
            events.append(f"skipped BUY {s}: risk headline - {bad[0]['title'][:80]}")
            continue
        opened += 1
        alloc = min(equity / g["max_positions"], st["cash"])
        if alloc < 10:
            break
        px = px_now(s) * (1 + slip * side)
        atr = float(sig.I[s]["atr"][t])
        sl, tp = px - side * g["sl_atr"] * atr, px + side * g["tp_atr"] * atr
        st["cash"] -= alloc
        st["positions"][s] = {"side": side, "qty": alloc * (1 - fee) / px, "entry": px, "cost": alloc, "held": 0,
                              "held_cost": 0.0, "stop": sl, "tp": tp, "opened": now_iso(), "opened_ts": bar_ts}
        tp = tp if g["use_tp"] else None
        events.append(f"{'BUY ' if side > 0 else 'SHORT'} {s} @ {px:.6g}  stop {sl:.6g}")
        ledger.open_signal(s, px, sl, tp, alloc, champ["rules"], "LONG" if side > 0 else "SHORT")
        max_h = g["max_hold"] * hours_per_bar
        tp_line = (f"Take-profit: <b>{ledger._fmt_px(tp)}</b> ({tp / px - 1:+.1%})" if tp else
                   f"Take-profit: none - closes on trend reversal or after {max_h:.0f}h at most")
        fa = getattr(ds, "ext", {}).get("fng")
        fv = float(fa[t]) if fa is not None else float("nan")
        mood = (f"Market mood: Fear &amp; Greed {fv:.0f} ({market.fng_label(fv)})\n" if fv == fv else "")
        heads = [n for n in market.load_news() if s in n["coins"]][:2]
        news_lines = "".join(f"• {ledger.esc(n['title'][:110])}\n" for n in heads)
        title = f"🟢 <b>BUY {s}</b>" if side > 0 else f"🔻 <b>SHORT {s}</b> (earns if the price falls)"
        alerts.append(f"{title}\n"
                    f"Entry: <b>{ledger._fmt_px(px)}</b>\n"
                    f"Stop-loss: <b>{ledger._fmt_px(sl)}</b> ({sl / px - 1:+.1%})"
                    f"{' - trailing' if g['trail'] else ''}\n{tp_line}\n"
                    f"Paper size: {alloc / equity:.0%} of portfolio\n{mood}"
                    f"{'Recent news:' + chr(10) + news_lines if news_lines else ''}\n"
                    f"Strategy: {ledger.esc(champ['rules'])}\n\n<i>Paper trading - not financial advice.</i>")

    equity = portfolio()
    st["last_bar_ts"] = bar_ts
    save_json(STATE, st)
    _append_csv(EQUITY, [ds.date(t), round(equity, 2), round(st["cash"], 2), len(st["positions"])],
                ["bar", "equity", "cash", "positions"])
    for e in events:
        journal({"event": "paper", "detail": e})
    ledger.write_performance(st["cash"], equity, cfg["starting_capital"],
                             [{"coin": s, "entry": p["entry"], "stop": p["stop"],
                               "tp": p["tp"] if g["use_tp"] else None, "cost": p["cost"], "side": p.get("side", 1),
                               "value": position_value(p, px_now(s)), "price": px_now(s)} for s, p in st["positions"].items()],
                             champ["rules"], ds.date(t))
    for a in alerts:
        notify.send(a)
    return {"status": "ok", "bar": ds.date(t), "equity": equity, "positions": list(st["positions"]),
            "events": events}


def live_review(cfg):
    """Self-review of the champion's live paper results. Returns a reason string if re-learning is advised."""
    champ = load_json(CHAMPION, None)
    if not champ or not os.path.exists(TRADES):
        return None
    with open(TRADES) as f:
        rows = [r for r in csv.DictReader(f) if r["champion"] == champ["promoted_at"]]
    P = cfg["paper"]
    if len(rows) < P["degrade_min_trades"]:
        return None
    pnl = [float(r["pnl"]) for r in rows]
    gains = sum(p for p in pnl if p > 0)
    losses = -sum(p for p in pnl if p <= 0)
    pf = gains / losses if losses > 0 else 99
    wr = sum(p > 0 for p in pnl) / len(pnl)
    if pf < P["degrade_profit_factor"]:
        return f"live degradation: {len(rows)} paper trades, profit factor {pf:.2f}, win rate {wr:.0%}"
    return None
