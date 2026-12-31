"""Builds site/index.html - a single-page dashboard with everything about the agent.
All data is embedded in the page, so it works as a static file (GitHub Pages)."""
import csv
import json
import os
from datetime import datetime, timedelta, timezone

import numpy as np

import explain
import ledger
import market
from profile_paths import LABEL, PAGE, PROFILE, REALITY, label
from data import load_dataset, tf_to_ms
from learner import CHAMPION, JOURNAL, ROOT, load_json
from paper import EQUITY, STATE
from strategy import backtest, normalize, position_value

SITE = os.path.join(ROOT, "site")
IST = timezone(timedelta(hours=5, minutes=30))


def _csv(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def agents(cfg, price):
    """One line per agent, so either page can compare them."""
    out = []
    for name in ["", *cfg.get("profiles", {})]:
        st = load_json(os.path.join(ROOT, "models", name, "paper_state.json"), None)
        cap = cfg.get("profiles", {}).get(name, {}).get("starting_capital", cfg["starting_capital"])
        rows = [r for r in _csv(os.path.join(ROOT, "logs", name, "signals.csv")) if r["status"] == "CLOSED" and r["pnl_pct"]]
        eq = st["cash"] + sum(position_value(p, price.get(s, p["entry"])) for s, p in st["positions"].items()) if st else cap
        wins = sum(float(r["pnl_pct"]) > 0 for r in rows)
        out.append({"name": label(name), "profile": name,
                    "page": f"{name or 'main'}.html", "return": eq / cap - 1,
                    "after_tax": ledger.after_tax([float(r["pnl_usd"]) for r in rows]) / cap, "trades": len(rows),
                    "win_rate": wins / len(rows) if rows else None,
                    "avg_pct": sum(float(r["pnl_pct"]) for r in rows) / len(rows) if rows else None,
                    "open": len(st["positions"]) if st else 0})
    return out


def collect(cfg, ds=None):
    ds = ds or load_dataset(cfg)
    champ = load_json(CHAMPION, None)
    st = load_json(STATE, {"cash": cfg["starting_capital"], "positions": {}})
    t = ds.n - 1
    price = {s: float(ds.c[s][t]) for s in ds.symbols if ds.c[s][t] == ds.c[s][t]}
    g = normalize(champ["genome"]) if champ else None

    positions = []
    for s, p in st.get("positions", {}).items():
        px = price.get(s, p["entry"])
        value = position_value(p, px)
        positions.append({"coin": s, "side": "LONG" if p.get("side", 1) > 0 else "SHORT", "opened": p.get("opened", ""), "entry": p["entry"], "price": px,
                          "stop": p["stop"], "tp": p["tp"] if g and g["use_tp"] else None,
                          "cost": p["cost"], "value": value, "pnl": value - p["cost"]})
    equity = st["cash"] + sum(p["value"] for p in positions)

    overall, per = ledger.stats()
    fix = lambda d: {k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in d.items()}
    signals = _csv(ledger.LEDGER)
    eq_rows = _csv(EQUITY)

    journal = []
    if os.path.exists(JOURNAL):
        with open(JOURNAL) as f:
            for line in f:
                try:
                    e = json.loads(line)
                except Exception:
                    continue
                if e.get("event") == "learning_cycle":
                    journal.append({"time": e["time"], "reason": e["reason"], "promoted": e["promoted"],
                                    "decision": e["decision"], "rules": e["challenger"]["rules"]})

    bt = None
    if champ:
        m = backtest(g, ds, 300, ds.n, cfg["starting_capital"], cfg["fee_rate"], cfg["slippage"], record=True)
        step = 6  # one point per day on 4h candles
        idx = list(range(0, len(m["equity"]), step)) + [len(m["equity"]) - 1]
        btc = ds.c[ds.regime_symbol][300:]
        base = btc[~np.isnan(btc)][0]
        bt = {"t": [int(ds.ts[300 + i]) for i in idx],
              "agent": [round(float(m["equity"][i]), 2) for i in idx],
              "btc": [round(float(cfg["starting_capital"] * btc[i] / base), 2) if btc[i] == btc[i] else None for i in idx],
              "holdout_start": int(ds.ts[ds.index_days_back(cfg["learning"]["holdout_days"])]),
              "metrics": {k: m[k] for k in ("total_return", "sharpe", "max_drawdown", "trades", "win_rate", "profit_factor")}}

    now = datetime.now(timezone.utc)
    step_ms = tf_to_ms(cfg["timeframe"])
    nxt = datetime.fromtimestamp(((int(now.timestamp() * 1000) // step_ms) + 1) * step_ms / 1000, tz=timezone.utc)
    why = explain.explain(champ["genome"], ds) if champ else None
    return {
        "label": LABEL, "profile": PROFILE, "agents": agents(cfg, price),
        "why": why, "why_text": explain.headline(why, st["positions"]) if why else "",
        "health": explain.punctuality(int(now.timestamp() * 1000), step_ms),
        "reality": load_json(REALITY, None),
        "updated_utc": now.strftime("%Y-%m-%d %H:%M"), "updated_ist": now.astimezone(IST).strftime("%d %b %Y, %H:%M"),
        "next_ist": nxt.astimezone(IST).strftime("%d %b, %H:%M"), "last_candle": ds.date(t),
        "tax": ledger.TAX, "start_capital": cfg["starting_capital"], "cash": st["cash"], "equity": equity,
        "paper_started": st.get("started", ""), "positions": positions,
        "overall": fix(overall), "per_coin": {c: fix(v) for c, v in per.items()},
        "signals": signals, "equity_curve": [{"t": r["bar"], "v": float(r["equity"])} for r in eq_rows],
        "champion": {"rules": champ["rules"], "promoted_at": champ["promoted_at"], "holdout": champ.get("holdout"),
                     "train": champ.get("train"), "history": champ.get("history", [])} if champ else None,
        "journal": journal[-30:], "backtest": bt, "prices": price,
        "universe": ds.symbols, "timeframe": cfg["timeframe"], "fee": cfg["fee_rate"],
        "fng": [{"d": d, "v": v} for d, v in sorted(market.load_fng().items())[-120:]],
        "news": market.load_news()[:25], "news_veto": cfg.get("news_veto", True),
    }


def _write(template, page, data):
    with open(os.path.join(ROOT, template), encoding="utf-8") as f:
        tpl = f.read()
    blob = json.dumps(data, default=float).replace("</", "<\\/")
    out = os.path.join(SITE, page)
    with open(out, "w", encoding="utf-8") as f:
        f.write(tpl.replace("/*__DATA__*/null", blob))
    return out


def build(cfg, ds=None):
    """Writes this agent's detail page and refreshes index.html, the simple overview of all agents."""
    ds = ds or load_dataset(cfg)
    data = collect(cfg, ds)
    os.makedirs(SITE, exist_ok=True)
    out = _write("dashboard_template.html", PAGE, data)
    part = {k: data[k] for k in ("label", "profile", "equity", "start_capital", "positions", "overall", "equity_curve", "why", "reality")}
    part.update(page=PAGE, signals=data["signals"][-30:])
    with open(os.path.join(SITE, f"overview_{PROFILE or 'main'}.json"), "w") as f:
        json.dump(part, f, default=float)
    parts = [load_json(os.path.join(SITE, f"overview_{n or 'main'}.json"), None) for n in ["", *cfg.get("profiles", {})]]
    # the picture uses the main agent's Bitcoin trend line, so it shows the same number as the agent's text
    main = (load_json(os.path.join(ROOT, "models", "champion.json"), None) or {}).get("genome", {})
    n = main["regime_len"] if main.get("regime_filter") else 240
    trend = []
    for s in ds.symbols:
        c, e = float(ds.c[s][-1]), float(ds.ind(s, "ema", n)[-1])
        if c == c and e == e:
            trend.append({"coin": s, "gap": c / e - 1})
    _write("overview_template.html", "index.html", {"agents": [p for p in parts if p], "trend": trend,
                                                    "trend_days": round(n * tf_to_ms(cfg["timeframe"]) / 86_400_000),
                                                    "updated": int(datetime.now(timezone.utc).timestamp() * 1000)})
    open(os.path.join(SITE, ".nojekyll"), "w").close()
    return out
