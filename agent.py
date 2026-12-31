"""Self-learning crypto trading agent - command line.

  python agent.py fetch            download / update Binance candles
  python agent.py learn            run one learning cycle (evolve + validate + maybe promote)
  python agent.py backtest         test the current champion on all history
  python agent.py paper            run the autonomous agent loop (paper money, runs until stopped)
  python agent.py paper --once     process just the latest candle and exit (for Task Scheduler / cron)
  python agent.py status           show champion, paper portfolio and last decisions
  python agent.py report           build report.html
  python agent.py dashboard        build site/index.html (the web dashboard)
  python agent.py demo             offline test on synthetic data (no internet needed)
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from data import load_dataset, make_exchange, tf_to_ms, update_all  # noqa: E402
from learner import CHAMPION, JOURNAL, MODEL_DIR, learn, load_json, save_json, upgrade_champion  # noqa: E402
from strategy import backtest, describe, position_value  # noqa: E402
import notify  # noqa: E402
from profile_paths import LABEL, PROFILE, apply_profile  # noqa: E402
from html import escape as notify_esc  # noqa: E402

AGENT_STATE = os.path.join(MODEL_DIR, "agent_state.json")


def load_cfg():
    with open(os.path.join(ROOT, "config.json")) as f:
        return apply_profile(json.load(f))


def fmt(m):
    return (f"return {m['total_return']:+.1%} | CAGR {m['cagr']:+.1%} | sharpe {m['sharpe']:.2f} | "
            f"max DD {m['max_drawdown']:.1%} | trades {m['trades']} | win rate {m['win_rate']:.0%} | "
            f"profit factor {m['profit_factor']:.2f}")


def cmd_backtest(cfg, ds=None):
    ds = ds or load_dataset(cfg)
    champ = load_json(CHAMPION, None)
    if not champ:
        print("No champion yet. Run: python agent.py learn")
        return
    print("Champion:", describe(champ["genome"]))
    m = backtest(champ["genome"], ds, 300, ds.n, cfg["starting_capital"], cfg["fee_rate"], cfg["slippage"])
    print(f"Full history {ds.date(300)} -> {ds.date(ds.n-1)}:\n  {fmt(m)}")
    b = ds.c[ds.regime_symbol]
    print(f"  (buy & hold {ds.regime_symbol}: {b[-1]/b[300]-1:+.1%})")


def live_prices(ex, symbols):
    try:
        tk = ex.fetch_tickers(symbols)
        return {s: float(tk[s]["last"]) for s in symbols if s in tk and tk[s].get("last")}
    except Exception:
        return {}


def check_fresh(ds, cfg, held=(), now_ms=None):
    """Stop the run (it is retried within the hour) rather than trade on missing prices."""
    from due import last_closed_open
    step_ms = tf_to_ms(cfg["timeframe"])
    want = last_closed_open(now_ms or int(time.time() * 1000), step_ms)
    if int(ds.ts[-1]) < want:
        raise RuntimeError(f"price data is out of date (latest candle {ds.date(ds.n - 1)} UTC)")
    for s in {ds.regime_symbol, *held}:
        if s in ds.c and ds.c[s][-1] != ds.c[s][-1] and any(x == x for x in ds.c[s][-4:-1]):
            raise RuntimeError(f"latest price for {s} is missing")
        if s not in ds.c:
            raise RuntimeError(f"no price data for {s}")


def weekly_summary(ds, cfg, ast):
    """One Telegram message a week, so silence never leaves you guessing whether the agent is alive."""
    import explain
    import ledger
    from paper import load_state
    week = datetime.now(timezone.utc).strftime("%G-W%V")
    champ = load_json(CHAMPION, None)
    if not notify.enabled() or not champ or ast.get("last_weekly") == week:
        return False
    st = load_state(cfg)
    px = {s: float(ds.c[s][-1]) for s in ds.symbols}
    eq = st["cash"] + sum(position_value(p, px.get(s, p["entry"])) for s, p in st["positions"].items())
    o, _ = ledger.stats()
    now_ms = int(time.time() * 1000)
    pu = explain.punctuality(now_ms, tf_to_ms(cfg["timeframe"]))
    health = f"\nChecks this week: {pu['checked']} of {pu['total']} candles, typical delay {pu['delay_min']} min" if pu and pu["checked"] else ""
    ok = notify.send(f"📊 <b>Weekly summary</b>\nTotal profit: <b>{eq / cfg['starting_capital'] - 1:+.2%}</b> since start\n"
                     f"Closed trades after Indian tax: <b>{o['pnl_after_tax'] / cfg['starting_capital']:+.2%}</b>\n"
                     f"Holding: {', '.join(s + (' (short)' if p.get('side', 1) < 0 else '') for s, p in st['positions'].items()) or 'cash'}\n"
                     f"Win rate: <b>{o['win_rate']:.0%}</b> ({o['wins']}W/{o['losses']}L), average per trade {o['avg_pct']:+.2f}%\n\n"
                     f"{notify_esc(explain.headline(explain.explain(champ['genome'], ds), st['positions']))}{health}\n\n"
                     f"{cfg.get('dashboard_url', '')}\n<i>Paper trading - not financial advice.</i>")
    if ok:
        ast["last_weekly"] = week
        save_json(AGENT_STATE, ast)
    return ok


def agent_cycle(cfg, ex=None, offline_ds=None):
    """One autonomous cycle: perceive -> (re)learn if due -> act -> self-review."""
    from paper import live_review, load_state, step
    ast = load_json(AGENT_STATE, {"last_learn": 0})
    if offline_ds is None:
        print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M')}] updating market data")
        import market
        news = market.load_news() if PROFILE else market.update_news()   # the main agent just fetched it
        flagged = [n for n in news if n["risk"] and n["coins"]]
        print(f"  news: {len(news)} recent headlines, {len(flagged)} flagged as risk for a coin")
        for left in (2, 1, 0):         # just after the close a coin can be a few seconds late: look again before skipping it
            update_all(cfg, verbose=False)
            ds = load_dataset(cfg)
            late = [s for s in ds.symbols if ds.c[s][-1] != ds.c[s][-1]]
            try:
                check_fresh(ds, cfg, load_state(cfg)["positions"])
                if not late or not left:
                    break
            except RuntimeError as e:
                if not left:
                    raise
                late = [str(e)]
            print("  waiting for prices:", ", ".join(late))
            time.sleep(30)
    else:
        ds = offline_ds

    upgrade_champion(ds, cfg)

    # decide whether to learn
    reason = None
    if not os.path.exists(CHAMPION):
        reason = "no strategy yet"
    elif time.time() - ast["last_learn"] > cfg["learning"]["relearn_every_days"] * 86400:
        reason = "scheduled re-learning"
    else:
        r = live_review(cfg)
        if r and time.time() - ast["last_learn"] > cfg["paper"].get("degrade_wait_days", 3) * 86400:
            reason = r
    if reason:
        entry = learn(ds, cfg, reason=reason)
        ast["last_learn"] = time.time()
        save_json(AGENT_STATE, ast)
        if entry.get("promoted"):
            h = entry["challenger"]["holdout"]
            notify.send(f"🧠 <b>New strategy adopted</b> ({entry['reason']})\n{notify_esc(entry['challenger']['rules'])}\n\n"
                        f"Test on unseen data: return {h['total_return']:+.1%}, win rate {h['win_rate']:.0%}, "
                        f"{h['trades']} trades")

    if notify.enabled() and not ast.get("telegram_hello"):
        champ = load_json(CHAMPION, None)
        if notify.send(f"✅ <b>{LABEL} connected</b>\nYou will get a message for every trade and strategy change.\n\n"
                       f"Current strategy: {notify_esc(champ['rules']) if champ else 'none yet'}"):
            ast["telegram_hello"] = True
            save_json(AGENT_STATE, ast)

    if notify.enabled() and not PROFILE and not ast.get("dashboard_link"):
        if notify.send("📊 <b>Your new dashboard is ready</b>\nBoth agents on one simple page, updated after every 4-hour check:\n"
                       f"{cfg.get('dashboard_url', '')}\n\n<i>If you still see the old page, reload it in two minutes.</i>"):
            ast["dashboard_link"] = True
            save_json(AGENT_STATE, ast)

    prices = live_prices(ex, ds.symbols) if ex else {}
    res = step(ds, cfg, prices)
    if res["status"] == "ok":
        if offline_ds is None:
            import explain
            explain.log_check(int(ds.ts[-1]), tf_to_ms(cfg["timeframe"]), int(time.time() * 1000))
        print(f"  bar {res['bar']}  equity {res['equity']:.2f}  holding {', '.join(res['positions']) or 'cash'}")
        for e in res["events"]:
            print("   ", e)
    else:
        print("  ", res["msg"])
    if offline_ds is None:
        weekly_summary(ds, cfg, ast)
    return res


def cmd_paper(cfg, once=False):
    ex = make_exchange(cfg["exchange"])
    step_ms = tf_to_ms(cfg["timeframe"])
    while True:
        try:
            agent_cycle(cfg, ex)
        except Exception as e:  # never die on a network hiccup
            print("  cycle error:", e)
            if once:            # in the cloud a crash must fail the run, so GitHub reports it and the next run retries
                raise
        if once:
            return
        now = int(time.time() * 1000)
        nxt = (now // step_ms + 1) * step_ms + cfg["paper"]["poll_buffer_seconds"] * 1000
        wake = datetime.fromtimestamp(nxt / 1000).strftime("%Y-%m-%d %H:%M")
        print(f"  sleeping until {wake}")
        time.sleep(max(5, (nxt - now) / 1000))


def cmd_status(cfg):
    from paper import load_state
    champ = load_json(CHAMPION, None)
    if champ:
        print("Champion strategy (promoted", champ["promoted_at"] + "):")
        print("  ", champ["rules"])
        h = champ.get("holdout_latest") or champ["holdout"]
        print(f"   unseen-data test: return {h['total_return']:+.1%}, sharpe {h['sharpe']:.2f}, "
              f"win {h['win_rate']:.0%}, PF {h['profit_factor']:.2f}, trades {h['trades']}")
        print(f"   strategies replaced so far: {len(champ.get('history', []))}")
    else:
        print("No champion yet.")
    print(f"\n[{LABEL}]")
    st = load_state(cfg)
    print(f"\nPaper portfolio: cash {st['cash']:.2f}, positions: {', '.join(st['positions']) or 'none'}")
    if os.path.exists(JOURNAL):
        print("\nRecent learning decisions:")
        with open(JOURNAL) as f:
            rows = [json.loads(x) for x in f if '"learning_cycle"' in x][-5:]
        for r in rows:
            print(f"  {r['time']}  {'PROMOTED' if r['promoted'] else 'kept    '}  {r['decision']}")


def cmd_demo(cfg):
    """Full offline rehearsal on synthetic data: learn -> backtest -> several paper steps."""
    import shutil
    from profile_paths import LOG_DIR
    from synthetic import synthetic_dataset
    if PROFILE != "demo":
        raise SystemExit("The demo starts from an empty memory, so it only runs as its own agent: set AGENT_PROFILE=demo first.")
    for d in (MODEL_DIR, LOG_DIR):
        shutil.rmtree(d, ignore_errors=True)
    cfg["learning"].update(population=24, generations=6, seed=7)
    ds_full = synthetic_dataset(cfg)
    print(f"Synthetic market: {len(ds_full.symbols)} coins, {ds_full.n} candles\n")
    learn(ds_full, cfg, reason="demo")
    print()
    cmd_backtest(cfg, ds_full)
    print("\nPaper-trading the last 60 candles one by one (simulated time):")
    from synthetic import truncated
    save_json(AGENT_STATE, {"last_learn": time.time()})
    for k in range(60, 0, -1):
        agent_cycle(cfg, offline_ds=truncated(ds_full, ds_full.n - k + 1))
    print()
    cmd_status(cfg)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["fetch", "learn", "backtest", "paper", "status", "report", "dashboard", "demo"])
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    cfg = load_cfg()
    if a.command == "fetch":
        print("Downloading candles from Binance...")
        update_all(cfg)
    elif a.command == "learn":
        learn(load_dataset(cfg), cfg, reason="manual")
        save_json(AGENT_STATE, {"last_learn": time.time()})
    elif a.command == "backtest":
        cmd_backtest(cfg)
    elif a.command == "paper":
        cmd_paper(cfg, once=a.once)
    elif a.command == "status":
        cmd_status(cfg)
    elif a.command == "report":
        from report import build_report
        print("Report written to", build_report(cfg))
    elif a.command == "dashboard":
        from dashboard import build
        print("Dashboard written to", build(cfg))
    elif a.command == "demo":
        cmd_demo(cfg)


if __name__ == "__main__":
    main()
