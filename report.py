"""Builds report.html: champion backtest, equity vs buy & hold, learning journal, paper results."""
import base64
import csv
import html
import io
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from data import load_dataset  # noqa: E402
from learner import CHAMPION, JOURNAL, ROOT, load_json  # noqa: E402
from paper import EQUITY, TRADES  # noqa: E402
from strategy import backtest, describe  # noqa: E402


def _img(fig):
    b = io.BytesIO()
    fig.savefig(b, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


def build_report(cfg, ds=None):
    ds = ds or load_dataset(cfg)
    champ = load_json(CHAMPION, None)
    parts = ["<h1>Crypto agent report</h1>"]
    if champ:
        g = champ["genome"]
        m = backtest(g, ds, 300, ds.n, cfg["starting_capital"], cfg["fee_rate"], cfg["slippage"], record=True)
        b = ds.c[ds.regime_symbol][300:]
        bh = cfg["starting_capital"] * b / b[0]
        dates = np.array(ds.ts[300:], dtype="datetime64[ms]")
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(dates, m["equity"], label="Agent (champion, after fees)")
        ax.plot(dates, bh, label=f"Buy & hold {ds.regime_symbol}", alpha=0.6)
        hs = ds.index_days_back(cfg["learning"]["holdout_days"])
        ax.axvspan(np.datetime64(int(ds.ts[hs]), "ms"), dates[-1], color="orange", alpha=0.12, label="latest unseen-data test")
        ax.set_yscale("log"); ax.legend(); ax.grid(alpha=0.3); ax.set_title("Equity (log scale)")
        rows = "".join(f"<tr><td>{k.replace('_',' ')}</td><td>{v:.2%}</td></tr>" if k in ("total_return", "cagr", "max_drawdown", "win_rate")
                       else f"<tr><td>{k.replace('_',' ')}</td><td>{v:.2f}</td></tr>"
                       for k, v in m.items() if k not in ("equity", "trade_list", "final_equity"))
        parts += [f"<h2>Current champion</h2><p>{html.escape(describe(g))}</p><p>Promoted {champ['promoted_at']}</p>",
                  f"<img src='{_img(fig)}'>", "<h3>Full-history backtest (mostly in-sample - treat with caution)</h3>",
                  f"<table>{rows}</table>"]
        if champ.get("history"):
            parts.append("<h3>Strategies it replaced</h3><ul>" + "".join(
                f"<li>{h['promoted_at']}: {html.escape(h['rules'])}</li>" for h in champ["history"]) + "</ul>")
    if os.path.exists(EQUITY):
        with open(EQUITY) as f:
            rows = list(csv.DictReader(f))
        if len(rows) > 1:
            fig, ax = plt.subplots(figsize=(10, 3))
            ax.plot([float(r["equity"]) for r in rows]); ax.grid(alpha=0.3); ax.set_title("Paper-trading equity")
            parts.append(f"<h2>Paper trading</h2><img src='{_img(fig)}'>")
    if os.path.exists(TRADES):
        with open(TRADES) as f:
            tr = list(csv.DictReader(f))
        if tr:
            wins = sum(float(t["pnl"]) > 0 for t in tr)
            parts.append(f"<p>{len(tr)} paper trades, win rate {wins/len(tr):.0%}, net P&L "
                         f"{sum(float(t['pnl']) for t in tr):+.2f}</p>")
    if os.path.exists(JOURNAL):
        with open(JOURNAL) as f:
            ev = [json.loads(x) for x in f if '"learning_cycle"' in x]
        trs = "".join(
            f"<tr><td>{e['time']}</td><td>{html.escape(e['reason'])}</td><td>{'PROMOTED' if e['promoted'] else 'kept'}</td>"
            f"<td>{html.escape(e['decision'])}</td><td>{html.escape('; '.join(e['changes'][:6]))}</td></tr>" for e in reversed(ev))
        parts.append("<h2>Learning journal</h2><table><tr><th>When</th><th>Why it learned</th><th>Result</th>"
                     f"<th>Decision</th><th>What changed</th></tr>{trs}</table>")
    style = ("<style>body{font-family:system-ui,sans-serif;max-width:1000px;margin:2em auto;padding:0 1em;color:#222}"
             "table{border-collapse:collapse;margin:1em 0}td,th{border:1px solid #ddd;padding:4px 8px;font-size:14px;text-align:left}"
             "img{max-width:100%}</style>")
    out = os.path.join(ROOT, "report.html")
    with open(out, "w", encoding="utf-8") as f:
        f.write(f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Crypto agent report</title>{style}</head><body>{''.join(parts)}"
                "<p><small>Paper trading only. Past and simulated results do not predict future returns.</small></p></body></html>")
    return out
