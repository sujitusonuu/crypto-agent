"""Record of every buy/sell recommendation and its outcome, plus win-rate and P&L statistics.

logs/signals.csv  - one row per recommendation: entry, stop-loss, take-profit, and how it ended
PERFORMANCE.md    - overall and per-coin win rate and P&L, open positions, recent signals
"""
import csv
import html
import json
import os
from datetime import datetime, timezone

from profile_paths import LABEL, LOG_DIR, PERF, PROFILE

ROOT = os.path.dirname(os.path.abspath(__file__))
LEDGER = os.path.join(LOG_DIR, "signals.csv")
with open(os.path.join(ROOT, "config.json")) as f:
    TAX = json.load(f).get("tax_on_wins", 0.0)      # India: 30% + 4% cess on every winning trade, nothing back for losses
FIELDS = ["id", "status", "coin", "side", "opened_utc", "entry", "stop_loss", "take_profit", "size_usd",
          "closed_utc", "exit", "result", "pnl_usd", "pnl_pct", "hours_held", "strategy"]
RESULT = {"stop": "SL HIT", "target": "TP HIT", "signal": "EXIT - trend reversal",
          "max_hold": "EXIT - time limit"}


def now_utc():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")


def _read():
    if not os.path.exists(LEDGER):
        return []
    with open(LEDGER, newline="") as f:
        return list(csv.DictReader(f))


def _write(rows):
    os.makedirs(os.path.dirname(LEDGER), exist_ok=True)
    tmp = LEDGER + ".tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, LEDGER)


def money(x):
    x = float(x)
    return f"{'+' if x >= 0 else '-'}${abs(x):,.2f}"


def _fmt_px(x):
    x = float(x)
    return f"{x:,.2f}" if x >= 100 else f"{x:.4g}" if x >= 1 else f"{x:.5g}"


def open_signal(coin, entry, stop, tp, size, strategy, side="LONG"):
    rows = _read()
    sid = str(len(rows) + 1)
    rows.append({"id": sid, "status": "OPEN", "coin": coin, "side": side, "opened_utc": now_utc(),
                 "entry": f"{entry:.8g}", "stop_loss": f"{stop:.8g}", "take_profit": f"{tp:.8g}" if tp else "",
                 "size_usd": f"{size:.2f}", "closed_utc": "", "exit": "", "result": "", "pnl_usd": "",
                 "pnl_pct": "", "hours_held": "", "strategy": strategy})
    _write(rows)
    return rows[-1]


def close_signal(coin, exit_px, reason, pnl, pnl_pct, hours):
    rows = _read()
    row = None
    for r in reversed(rows):
        if r["coin"] == coin and r["status"] == "OPEN":
            row = r
            break
    if row is None:  # position opened before the ledger existed
        row = {k: "" for k in FIELDS}
        row.update(id=str(len(rows) + 1), coin=coin, opened_utc="(before ledger)")
        rows.append(row)
    row.update(status="CLOSED", closed_utc=now_utc(), exit=f"{exit_px:.8g}", result=RESULT.get(reason, reason),
               pnl_usd=f"{pnl:.2f}", pnl_pct=f"{pnl_pct * 100:.2f}", hours_held=f"{hours:.0f}")
    _write(rows)
    return row


def after_tax(pnls):
    """Profit left if every winning trade is taxed and losing trades cannot be deducted."""
    return sum(pnls) - TAX * sum(p for p in pnls if p > 0)


def stats():
    """Overall and per-coin statistics from closed signals."""
    closed = [r for r in _read() if r["status"] == "CLOSED" and r["pnl_usd"] != ""]

    def agg(rows):
        n = len(rows)
        pnl = [float(r["pnl_usd"]) for r in rows]
        pc = [float(r["pnl_pct"]) for r in rows]
        wins = sum(p > 0 for p in pnl)
        gains = sum(p for p in pnl if p > 0)
        losses = -sum(p for p in pnl if p <= 0)
        return {"trades": n, "wins": wins, "losses": n - wins, "win_rate": wins / n if n else 0.0,
                "avg_pct": sum(pc) / n if n else 0.0, "sum_pct": sum(pc),
                "avg_win_pct": sum(p for p in pc if p > 0) / wins if wins else 0.0,
                "avg_loss_pct": sum(p for p in pc if p <= 0) / (n - wins) if n > wins else 0.0,
                "best_pct": max(pc) if pc else 0.0, "worst_pct": min(pc) if pc else 0.0,
                "pnl": sum(pnl), "pnl_after_tax": after_tax(pnl), "tp_hits": sum(r["result"] == "TP HIT" for r in rows),
                "sl_hits": sum(r["result"] == "SL HIT" for r in rows),
                "other_exits": sum(r["result"] not in ("TP HIT", "SL HIT") for r in rows),
                "profit_factor": gains / losses if losses > 0 else (float("inf") if gains else 0.0),
                "best": max(pnl) if pnl else 0.0, "worst": min(pnl) if pnl else 0.0}

    per = {}
    for r in closed:
        per.setdefault(r["coin"], []).append(r)
    return agg(closed), {c: agg(v) for c, v in sorted(per.items())}


def coin_line(coin):
    o, per = stats()
    c = per.get(coin)
    cl = (f"{coin}: {c['wins']}W/{c['losses']}L ({c['win_rate']:.0%}), average {c['avg_pct']:+.2f}% per trade"
          if c else f"{coin}: first closed trade")
    ol = f"All coins: {o['wins']}W/{o['losses']}L ({o['win_rate']:.0%}), average {o['avg_pct']:+.2f}% per trade"
    return cl, ol


def write_performance(cash, equity, start_capital, open_positions, champ_rules, last_bar):
    """open_positions: list of dicts coin, side, entry, stop, tp, cost, price, value."""
    o, per = stats()
    rows = _read()
    pf = lambda x: "∞" if x == float("inf") else f"{x:.2f}"
    L = [f"# Crypto agent - performance ({LABEL})", "",
         f"_Updated {now_utc()} UTC (last candle {last_bar} UTC). Paper trading with virtual money - not financial advice._", "",
         "## Overall", "",
         "| Portfolio value | Total return | Closed trades after tax* | Closed trades | Wins | Losses | Win rate | Average per trade | Average win | Average loss | Realised P&L | Profit factor | TP hits | SL hits | Other exits |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
         f"| ${equity:,.2f} | {equity / start_capital - 1:+.2%} | {o['pnl_after_tax'] / start_capital:+.2%} | {o['trades']} | {o['wins']} | {o['losses']} | "
         f"{o['win_rate']:.0%} | {o['avg_pct']:+.2f}% | {o['avg_win_pct']:+.2f}% | {o['avg_loss_pct']:+.2f}% | {money(o['pnl'])} | {pf(o['profit_factor'])} | {o['tp_hits']} | {o['sl_hits']} | {o['other_exits']} |",
         "", f"_* Indian tax rule for crypto: {TAX:.1%} on every winning trade, losses cannot be deducted._", "", "## By coin", ""]
    if per:
        L += ["| Coin | Trades | Wins | Losses | Win rate | Average per trade | Sum of trades | Best | Worst | TP hits | SL hits |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for c, s in sorted(per.items(), key=lambda kv: kv[1]["sum_pct"], reverse=True):
            L.append(f"| {c} | {s['trades']} | {s['wins']} | {s['losses']} | {s['win_rate']:.0%} | {s['avg_pct']:+.2f}% | "
                     f"{s['sum_pct']:+.1f}% | {s['best_pct']:+.1f}% | {s['worst_pct']:+.1f}% | {s['tp_hits']} | {s['sl_hits']} |")
    else:
        L.append("No closed trades yet.")
    L += ["", "## Open positions", ""]
    if open_positions:
        L += ["| Coin | Side | Entry | Stop-loss | Take-profit | Now | Unrealised P&L |", "|---|---|---|---|---|---|---|"]
        for p in open_positions:
            u = p["value"] - p["cost"]
            L.append(f"| {p['coin']} | {'LONG' if p.get('side', 1) > 0 else 'SHORT'} | {_fmt_px(p['entry'])} | {_fmt_px(p['stop'])} | "
                     f"{_fmt_px(p['tp']) if p['tp'] else '-'} | {_fmt_px(p['price'])} | {money(u)} ({u / p['cost']:+.1%}) |")
    else:
        L.append(f"None - holding ${cash:,.2f} cash.")
    L += ["", "## Current strategy", "", champ_rules, "", "## Last 25 signals", ""]
    if rows:
        L += ["| # | Coin | Side | Opened (UTC) | Entry | SL | TP | Closed (UTC) | Exit | Result | P&L |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in reversed(rows[-25:]):
            res = r["result"] or "OPEN"
            pnl = f"{money(float(r['pnl_usd']))} ({float(r['pnl_pct']):+.1f}%)" if r["pnl_usd"] else ""
            L.append(f"| {r['id']} | {r['coin']} | {r.get('side') or 'LONG'} | {r['opened_utc']} | {_fmt_px(r['entry']) if r['entry'] else ''} | "
                     f"{_fmt_px(r['stop_loss']) if r['stop_loss'] else ''} | {_fmt_px(r['take_profit']) if r['take_profit'] else '-'} | "
                     f"{r['closed_utc']} | {_fmt_px(r['exit']) if r['exit'] else ''} | {res} | {pnl} |")
    else:
        L.append("No signals yet.")
    L += ["", f"Full record: [logs/{PROFILE + '/' if PROFILE else ''}signals.csv](logs/{PROFILE + '/' if PROFILE else ''}signals.csv)", ""]
    with open(PERF, "w", encoding="utf-8") as f:
        f.write("\n".join(L))


def esc(s):
    return html.escape(str(s))
