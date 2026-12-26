"""Automated QA checks. Run:  python tests.py
Each test runs in a throw-away copy of the project, so it never touches the real agent's files.
Exit code 0 = all passed. The cloud workflow runs this before every trading cycle."""
import copy
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import textwrap

ROOT = os.path.dirname(os.path.abspath(__file__))
FILES = [f for f in os.listdir(ROOT) if f.endswith(".py") or f in ("config.json", "dashboard_template.html", "reality_check.json")]


def run_isolated(code):
    d = tempfile.mkdtemp(prefix="agent_test_")
    try:
        for f in FILES:
            shutil.copy(os.path.join(ROOT, f), d)
        env = {k: v for k, v in os.environ.items() if not k.startswith("TELEGRAM")}
        r = subprocess.run([sys.executable, "-c", textwrap.dedent(code)], cwd=d, env=env,
                           capture_output=True, text=True, timeout=600)
        return r.returncode, (r.stdout + r.stderr).strip()
    finally:
        shutil.rmtree(d, ignore_errors=True)


PRELUDE = """
import json, random, copy, sys, os
sys.path.insert(0, os.getcwd())
import numpy as np, pandas as pd
from data import Dataset
from synthetic import synthetic_dataset, truncated
from strategy import backtest, random_genome, normalize
cfg = json.load(open('config.json'))
"""

TESTS = {
"no look-ahead: changing future prices never changes past results": PRELUDE + """
ds = synthetic_dataset(cfg); ds2 = copy.deepcopy(ds); ds2._cache = {}
end = ds.n - 1500; r = np.random.default_rng(0)
for s in ds2.symbols:
    for a in (ds2.o, ds2.h, ds2.l, ds2.c, ds2.v): a[s][end + 1:] *= r.uniform(0.5, 1.5, len(a[s][end + 1:]))
if hasattr(ds2, 'ext'):
    for k in ds2.ext: ds2.ext[k][end + 1:] = r.uniform(0, 100, len(ds2.ext[k][end + 1:]))
rng = random.Random(1); bad = 0
for i in range(40):
    g = random_genome(rng)
    for k in ('vol_filter', 'htf_filter', 'breadth_filter', 'fng_filter'):
        if k in g: g[k] = (i + len(k)) % 2 == 0
    bad += abs(backtest(g, ds, 400, end)['final_equity'] - backtest(g, ds2, 400, end)['final_equity']) > 1e-6
assert bad == 0, f"{bad}/40 strategies changed"
""",

"no free money: random strategies lose about the fees on a fair-coin market": PRELUDE + """
rets = []; rng = random.Random(2)
for seed in range(6):                     # several independent markets, so one lucky price path cannot decide it
    r = np.random.default_rng(seed); fr = {}
    for s in cfg['symbols']:              # candles built from 48 small steps, so stops fill as in a real, continuous market
        sd = 0.015 / 48 ** 0.5
        w = 100 * np.exp(np.r_[0, np.cumsum(r.normal(-sd * sd / 2, sd, 6000 * 48))])
        o = w[:-1:48]; c = w[48::48]; x = w[1:].reshape(6000, 48)
        fr[s] = pd.DataFrame({'ts': np.arange(6000) * 14400000, 'open': o, 'high': np.maximum(o, x.max(1)),
                              'low': np.minimum(o, x.min(1)), 'close': c, 'volume': 1.0})
    d0 = Dataset(fr, '4h')
    for _ in range(25):
        rets += [t[6] for t in backtest(random_genome(rng), d0, 400, 6000, record=True)['trade_list']]
m = np.mean(rets); se = np.std(rets) / len(rets) ** 0.5
assert len(rets) > 5000 and m < -0.001, f"average trade {m:.3%} over {len(rets)} trades should lose about the 0.3% costs"
print(f"paper market: average trade {m:+.2%} over {len(rets)} trades")
""",

"fees and slippage are charged on every buy and sell": PRELUDE + """
n = 400; c = np.full(n, 100.0); c[300:] = 200.0
fr = {'BTC/USDT': pd.DataFrame({'ts': np.arange(n) * 14400000, 'open': c, 'high': c, 'low': c, 'close': c, 'volume': 1.0})}
d = Dataset(fr, '4h')
g = normalize(random_genome(random.Random(0))); g.update(mode='breakout', don_len=10, mom_len=6, mom_thresh=-0.05, rsi_max=101,
    regime_filter=False, use_tp=False, trail=False, max_hold=5, max_positions=1, sl_atr=1.0, vol_filter=False, htf_filter=False,
    breadth_filter=False, max_atr_pct=1.0)
m = backtest(g, d, 250, n, 10000, 0.001, 0.0005, record=True)
t = m['trade_list'][0]
gross = 200.0 / 200.0 - 1  # flat after the jump; entry and exit both at 200
expected = (1 - 0.001) ** 2 * (1 - 0.0005) / (1 + 0.0005) - 1
assert abs(t[6] - expected) < 1e-6, f"round trip {t[6]:.6f} vs expected {expected:.6f}"
""",

"paper trader makes the same trades as the backtest": PRELUDE + """
import paper, ledger, learner
ds = synthetic_dataset(cfg)
g = normalize(random_genome(random.Random(11))); g.update(mode='breakout', don_len=30, mom_thresh=0.0, regime_filter=False, max_positions=3,
    trail=True, use_tp=True, tp_atr=4.0, sl_atr=2.0, max_hold=40, vol_filter=False, htf_filter=False, breadth_filter=False, max_atr_pct=1.0, rsi_max=95)
learner.save_json(learner.CHAMPION, {'genome': g, 'rules': 'test', 'promoted_at': 'T'})
start = ds.n - 700
st = paper.load_state(cfg)
st['last_bar_ts'] = int(ds.ts[start - 1]); learner.save_json(paper.STATE, st)
for k in range(start, ds.n):
    paper.step(truncated(ds, k + 1), cfg)
bt = backtest(g, ds, start, ds.n, cfg['starting_capital'], cfg['fee_rate'], cfg['slippage'], record=True)
pt = [r for r in ledger._read() if r['status'] == 'CLOSED']
st = paper.load_state(cfg)
peq = st['cash'] + sum(p['qty'] * float(ds.c[s][-1]) for s, p in st['positions'].items())
btn = len([t for t in bt['trade_list'] if t[7] != 'end'])
diff = abs(peq / bt['final_equity'] - 1)
assert abs(len(pt) - btn) <= max(2, 0.1 * btn), f"paper {len(pt)} trades vs backtest {btn}"
assert diff < 0.03, f"paper equity {peq:.0f} vs backtest {bt['final_equity']:.0f} ({diff:.1%} apart)"
print(f"paper {len(pt)} trades / equity {peq:.0f}; backtest {btn} trades / equity {bt['final_equity']:.0f}")
""",

"a missed 4-hour run does not skip a stop-loss": PRELUDE + """
import paper, ledger, learner
ds = synthetic_dataset(cfg)
g = normalize(random_genome(random.Random(11))); g.update(mode='breakout', don_len=30, mom_thresh=0.0, regime_filter=False, max_positions=3,
    trail=True, use_tp=False, sl_atr=1.5, max_hold=60, vol_filter=False, htf_filter=False, breadth_filter=False, max_atr_pct=1.0, rsi_max=95)
learner.save_json(learner.CHAMPION, {'genome': g, 'rules': 'test', 'promoted_at': 'T'})
start = ds.n - 700
st = paper.load_state(cfg); st['last_bar_ts'] = int(ds.ts[start - 1]); learner.save_json(paper.STATE, st)
k = start; missed = 0
while k < ds.n:                     # run only every 3rd candle, like a scheduler that skipped two runs
    before = {s: dict(p) for s, p in paper.load_state(cfg)['positions'].items()}
    prev_t = int(np.searchsorted(ds.ts, paper.load_state(cfg)['last_bar_ts']))
    paper.step(truncated(ds, k + 1), cfg)
    after = paper.load_state(cfg)['positions']
    for s, p in before.items():
        if s in after and after[s].get('opened_ts') == p.get('opened_ts'):
            lows = ds.l[s][prev_t + 1:k + 1]
            missed += int(len(lows) and np.nanmin(lows) <= p['stop'] * 0.9999)
    k += 3
assert missed == 0, f"{missed} positions should already have been stopped out"
""",

"old saved strategies still load and behave the same": PRELUDE + """
ds = synthetic_dataset(cfg)
old = {k: v for k, v in random_genome(random.Random(3)).items() if k in ('mode','ema_fast','ema_slow','mom_len','mom_thresh','don_len','rsi_len','rsi_max','rsi_entry','rsi_exit','regime_filter','regime_len','atr_len','sl_atr','tp_atr','use_tp','trail','max_hold','max_positions')}
if old['mode'] == 'pullback': old['mode'] = 'trend'
a = backtest(old, ds, 400, ds.n)['final_equity']; b = backtest(normalize(old), ds, 400, ds.n)['final_equity']
assert abs(a - b) < 1e-6
""",

"win rate and P&L statistics are computed correctly": PRELUDE + """
import ledger
ledger.open_signal('AAA/USDT', 10, 9, None, 100, 's'); ledger.close_signal('AAA/USDT', 11, 'target', 10.0, 0.1, 4)
ledger.open_signal('AAA/USDT', 10, 9, None, 100, 's'); ledger.close_signal('AAA/USDT', 9, 'stop', -10.0, -0.1, 4)
ledger.open_signal('BBB/USDT', 10, 9, None, 100, 's'); ledger.close_signal('BBB/USDT', 12, 'signal', 20.0, 0.2, 8)
o, per = ledger.stats()
assert o['trades'] == 3 and o['wins'] == 2 and abs(o['win_rate'] - 2/3) < 1e-9 and abs(o['pnl'] - 20) < 1e-9
assert o['tp_hits'] == 1 and o['sl_hits'] == 1 and o['other_exits'] == 1
assert abs(o['avg_pct'] - 20/3) < 0.01 and abs(o['sum_pct'] - 20) < 1e-9 and o['avg_win_pct'] == 15 and o['avg_loss_pct'] == -10
assert per['AAA/USDT']['win_rate'] == 0.5 and per['BBB/USDT']['pnl'] == 20
""",

"news safety rule: no buying a coin with a fresh hack/exploit headline": PRELUDE + """
import paper, ledger, learner, market, time
ds = synthetic_dataset(cfg)
os.makedirs('logs', exist_ok=True)
items = [{"time": "", "ts": int(time.time()), "title": f"{c} exploit drains funds", "link": "", "source": "test",
          "coins": [c], "risk": ["exploit"], "good": []} for c in cfg['symbols']]
json.dump({"items": items}, open(market.NEWS_FILE, 'w'))
g = normalize(random_genome(random.Random(11))); g.update(mode='breakout', don_len=30, mom_thresh=0.0, regime_filter=False, max_positions=3,
    vol_filter=False, htf_filter=False, breadth_filter=False, fng_filter=False, max_atr_pct=1.0, rsi_max=95)
learner.save_json(learner.CHAMPION, {'genome': g, 'rules': 'test', 'promoted_at': 'T'})
start = ds.n - 300
st = paper.load_state(cfg); st['last_bar_ts'] = int(ds.ts[start - 1]); learner.save_json(paper.STATE, st)
for k in range(start, ds.n):
    paper.step(truncated(ds, k + 1), cfg)
assert not ledger._read(), f"{len(ledger._read())} buys despite risk headlines"
assert backtest(g, ds, start, ds.n)['trades'] > 0, "test needs a strategy that would otherwise trade"
""",

"Fear & Greed: each candle sees only the previous day's value": PRELUDE + """
import market
day = 86_400_000; base = 1796515200000   # 2026-12-06 00:00 UTC
ts = [base + h * 3_600_000 for h in (0, 4, 8, 20, 24)]
v = market.align_fng(ts, {'2026-12-05': 9, '2026-12-06': 8, '2026-12-07': 50})
assert list(v) == [9, 9, 9, 9, 8], list(v)
""",

"scheduler gate: works once per candle, and always catches up": PRELUDE + """
from due import is_due, last_closed_open
H = 3_600_000; step = 4 * H; base = 1796515200000          # a 00:00 UTC candle open
assert last_closed_open(base + step + 5 * 60_000, step) == base
assert is_due(base + step + 5 * 60_000, base - step, step)        # candle just closed: check it
assert not is_due(base + step + 5 * 60_000, base, step)           # already checked: skip
assert not is_due(base + step + 30_000, base - step + step, step)
assert not is_due(base + step - 1, base - step, step)             # candle still forming: wait
assert is_due(base + 9 * H, base - step, step)                    # earlier runs were dropped: catch up
""",

"buy checklist always agrees with what the trader does": PRELUDE + """
import explain
from strategy import Signals
ds = synthetic_dataset(cfg); rng = random.Random(8); yes = 0
for i in range(60):
    g = random_genome(rng)
    if i % 2: g.update(vol_filter=False, htf_filter=False, max_atr_pct=1.0)
    sig = Signals(g, ds)
    for t in range(1700 + i, ds.n, 97):
        ex = explain.explain(g, ds, t, sig)
        assert all(m['ok'] for m in ex['market']) == bool(sig.regime_ok(t)), (g['mode'], t, ex['market'])
        for c in ex['coins']:
            a = all(k['ok'] for k in c['checks']); b = sig.entry_score(c['coin'], t) is not None
            assert a == b, (g['mode'], c); yes += b
assert yes > 200, yes
""",

"stale or missing prices stop the run instead of trading blind": PRELUDE + """
import agent
ds = synthetic_dataset(cfg); now = int(ds.ts[-1]) + 4 * 3_600_000 + 300_000
agent.check_fresh(ds, cfg, ['ETH/USDT'], now)
def fails(*a):
    try: agent.check_fresh(*a)
    except RuntimeError: return True
    return False
assert fails(ds, cfg, [], now + 4 * 3_600_000), 'old data accepted'
ds.c['ETH/USDT'] = ds.c['ETH/USDT'].copy(); ds.c['ETH/USDT'][-1] = np.nan
assert fails(ds, cfg, ['ETH/USDT'], now), 'missing price for a held coin accepted'
assert not fails(ds, cfg, [], now), 'a coin that is not held should not block the run'
""",

"a crash in the cloud fails the run instead of looking green": PRELUDE + """
import agent
agent.agent_cycle = lambda *a, **k: (_ for _ in ()).throw(ConnectionError('Binance down'))
try: agent.cmd_paper(cfg, once=True)
except ConnectionError: pass
else: raise AssertionError('crash was hidden')
""",

"weekly summary is sent once a week": PRELUDE + """
import agent, notify, learner, explain, time
ds = synthetic_dataset(cfg); sent = []
notify.enabled = lambda: True; notify.send = lambda t: sent.append(t) or True
learner.save_json(learner.CHAMPION, {'genome': random_genome(random.Random(4)), 'rules': 'r', 'promoted_at': 'T'})
now = int(time.time() * 1000); step = 14_400_000; b = (now // step - 1) * step
for k, d in ((3, 10), (1, 40), (0, 20)): explain.log_check(b - k * step, step, b - k * step + step + d * 60_000)
ast = {}
assert agent.weekly_summary(ds, cfg, ast) and not agent.weekly_summary(ds, cfg, ast) and len(sent) == 1
assert '3 of 4 candles, typical delay 20 min' in sent[0], sent[0]
""",

"no coin limit: an old 2-coin strategy is upgraded and can hold every coin": PRELUDE + """
import learner, paper
ds = synthetic_dataset(cfg)
g = dict(random_genome(random.Random(3))); g.update(mode='trend', ema_fast=5, ema_slow=20, mom_thresh=-0.05, rsi_max=101, max_positions=2, regime_filter=False,
    vol_filter=False, htf_filter=False, breadth_filter=False, fng_filter=False, max_atr_pct=1.0, use_tp=False, trail=False, sl_atr=6.0, max_hold=180)
learner.save_json(learner.CHAMPION, {'genome': g, 'rules': 'up to 2 coins', 'promoted_at': 'T', 'holdout': {}})
assert learner.upgrade_champion(ds, cfg) and not learner.upgrade_champion(ds, cfg)
c = learner.load_json(learner.CHAMPION, None)
assert c['genome']['max_positions'] == 10 and 'no limit' in c['rules'] and c['holdout']['trades'] > 0
most = 0
for k in range(ds.n - 200, ds.n):
    paper.step(truncated(ds, k + 1), cfg); st = paper.load_state(cfg); most = max(most, len(st['positions']))
    assert st['cash'] > -1e-6
assert most >= 6, f'never held more than {most}'
""",

"dashboard builds without errors": PRELUDE + """
import dashboard
out = dashboard.build(cfg, synthetic_dataset(cfg))
html = open(out, encoding='utf-8').read()
assert '/*__DATA__*/' not in html and len(html) > 5000
""",
}


def main():
    failed = 0
    for name, code in TESTS.items():
        rc, out = run_isolated(code)
        ok = rc == 0
        failed += not ok
        print(("PASS  " if ok else "FAIL  ") + name)
        if out and (not ok or "paper" in out[:6]):
            print("      " + out.splitlines()[-1][:300])
    print(f"\n{len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
