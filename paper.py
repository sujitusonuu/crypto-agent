"""Paper trader: runs the current champion strategy on live Binance prices with virtual money.

Each step (called once per closed candle):
  1. manage open positions: stop-loss / take-profit hit during the last candle? trail stops
  2. exit on signals or max holding time
  3. enter new positions ranked by the strategy's score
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
from strategy import Signals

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
    events = []
    if st.get("champion_since") != champ["promoted_at"]:
        st["champion_since"] = champ["promoted_at"]
        events.append(f"now trading champion promoted {champ['promoted_at']}")

    def close(s, px, reason):
        p = st["positions"].pop(s)
        proceeds = p["qty"] * px * (1 - fee)
        st["cash"] += proceeds
        pnl = proceeds - p["cost"]
        _append_csv(TRADES, [p["opened"], now_iso(), s, round(p["entry"], 8), round(px, 8), round(p["qty"], 8),
                             round(pnl, 2), round(pnl / p["cost"], 4), reason, champ["promoted_at"]],
                    ["opened", "closed", "symbol", "entry", "exit", "qty", "pnl", "return", "reason", "champion"])
        events.append(f"SELL {s} @ {px:.6g} ({reason}) pnl {pnl:+.2f}")
        row = ledger.close_signal(s, px, reason, pnl, pnl / p["cost"], p["held"] * hours_per_bar)
        coin_rec, all_rec = ledger.coin_line(s)
        icon = {"target": "✅", "stop": "🛑"}.get(reason, "🔴")
        notify.send(f"{icon} <b>SELL {s}</b> - {row['result']}\n"
                    f"Entry {ledger._fmt_px(p['entry'])} → Exit {ledger._fmt_px(px)}\n"
                    f"Profit: <b>{pnl / p['cost']:+.2%}</b>, held {p['held'] * hours_per_bar:.0f}h\n\n"
                    f"{coin_rec}\n{all_rec}\n\n<i>Paper trading - not financial advice.</i>")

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
            if l <= p["stop"]:
                close(s, min(o, p["stop"]) * (1 - slip), "stop")   # a gap below the stop fills at the open
            elif g["use_tp"] and h >= p["tp"]:
                close(s, max(o, p["tp"]) * (1 - slip), "target")
        if i < t:  # a skipped candle: trail the stop and count the bar, as if the agent had run then
            for s, p in st["positions"].items():
                c = float(ds.c[s][i])
                if g["trail"] and c == c:
                    p["stop"] = max(p["stop"], c - g["sl_atr"] * float(sig.I[s]["atr"][i]))
                if int(ds.ts[i]) > p["opened_ts"]:
                    p["held"] += 1
    if len(bars) > 1:
        events.append(f"caught up on {len(bars) - 1} missed candle(s)")

    # 2) trail, age, signal exits
    just_sold = set()       # not bought back in the same step (same as the backtest)
    for s in list(st["positions"]):
        p = st["positions"][s]
        c = float(ds.c[s][t])
        if g["trail"] and c == c:
            p["stop"] = max(p["stop"], c - g["sl_atr"] * float(sig.I[s]["atr"][t]))
        p["held"] += 1
        if p["held"] >= g["max_hold"] or sig.exit_signal(s, t):
            close(s, px_now(s) * (1 - slip), "max_hold" if p["held"] >= g["max_hold"] else "signal")
            just_sold.add(s)

    # 3) entries
    equity = st["cash"] + sum(p["qty"] * px_now(s) for s, p in st["positions"].items())
    slots = g["max_positions"] - len(st["positions"])
    if slots > 0 and sig.regime_ok(t):
        cands = sorted(((sig.entry_score(s, t), s) for s in ds.symbols if s not in st["positions"] and s not in just_sold),
                       key=lambda x: (x[0] is not None, x[0] or 0), reverse=True)
        bought = 0
        for sc, s in cands:
            if sc is None or bought >= slots:
                break
            bad = market.risk_headlines(s) if cfg.get("news_veto", True) else []
            if bad:
                events.append(f"skipped BUY {s}: risk headline - {bad[0]['title'][:80]}")
                continue
            bought += 1
            alloc = min(equity / g["max_positions"], st["cash"])
            if alloc < 10:
                break
            px = px_now(s) * (1 + slip)
            atr = float(sig.I[s]["atr"][t])
            st["cash"] -= alloc
            st["positions"][s] = {"qty": alloc * (1 - fee) / px, "entry": px, "cost": alloc, "held": 0,
                                  "stop": px - g["sl_atr"] * atr, "tp": px + g["tp_atr"] * atr,
                                  "opened": now_iso(), "opened_ts": bar_ts}
            events.append(f"BUY  {s} @ {px:.6g}  stop {px - g['sl_atr']*atr:.6g}")
            sl, tp = px - g["sl_atr"] * atr, (px + g["tp_atr"] * atr) if g["use_tp"] else None
            ledger.open_signal(s, px, sl, tp, alloc, champ["rules"])
            max_h = g["max_hold"] * hours_per_bar
            tp_line = (f"Take-profit: <b>{ledger._fmt_px(tp)}</b> ({tp / px - 1:+.1%})" if tp else
                       f"Take-profit: none - sells on trend reversal or after {max_h:.0f}h at most")
            fa = getattr(ds, "ext", {}).get("fng")
            fv = float(fa[t]) if fa is not None else float("nan")
            mood = (f"Market mood: Fear &amp; Greed {fv:.0f} ({market.fng_label(fv)})\n" if fv == fv else "")
            heads = [n for n in market.load_news() if s in n["coins"]][:2]
            news_lines = "".join(f"• {ledger.esc(n['title'][:110])}\n" for n in heads)
            notify.send(f"🟢 <b>BUY {s}</b>\n"
                        f"Entry: <b>{ledger._fmt_px(px)}</b>\n"
                        f"Stop-loss: <b>{ledger._fmt_px(sl)}</b> ({sl / px - 1:+.1%})"
                        f"{' - trailing' if g['trail'] else ''}\n{tp_line}\n"
                        f"Paper size: {alloc / equity:.0%} of portfolio\n{mood}"
                        f"{'Recent news:' + chr(10) + news_lines if news_lines else ''}\n"
                        f"Strategy: {ledger.esc(champ['rules'])}\n\n<i>Paper trading - not financial advice.</i>")

    equity = st["cash"] + sum(p["qty"] * px_now(s) for s, p in st["positions"].items())
    st["last_bar_ts"] = bar_ts
    save_json(STATE, st)
    _append_csv(EQUITY, [ds.date(t), round(equity, 2), round(st["cash"], 2), len(st["positions"])],
                ["bar", "equity", "cash", "positions"])
    for e in events:
        journal({"event": "paper", "detail": e})
    ledger.write_performance(st["cash"], equity, cfg["starting_capital"],
                             [{"coin": s, "entry": p["entry"], "stop": p["stop"],
                               "tp": p["tp"] if g["use_tp"] else None, "qty": p["qty"], "cost": p["cost"],
                               "price": px_now(s)} for s, p in st["positions"].items()],
                             champ["rules"], ds.date(t))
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
