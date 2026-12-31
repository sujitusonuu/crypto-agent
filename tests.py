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
FILES = [f for f in os.listdir(ROOT) if f.endswith(".py") or f in ("config.json", "dashboard_template.html", "overview_template.html") or f.startswith("reality_check")]


def run_isolated(code):
    d = tempfile.mkdtemp(prefix="agent_test_")
    try:
        for f in FILES:
            shutil.copy(os.path.join(ROOT, f), d)
        env = {k: v for k, v in os.environ.items() if not k.startswith("TELEGRAM") and k != "AGENT_PROFILE"}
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
"fast backtest rules equal the one-candle rules the paper trader uses": PRELUDE + """
from strategy import Signals
ds = synthetic_dataset(cfg); rng = random.Random(6); n = yes = 0
for i in range(60):
    g = random_genome(rng); g['short'] = i % 3 > 0
    if i % 2: g.update(vol_filter=False, htf_filter=False, max_atr_pct=1.0)
    sig = Signals(g, ds)
    for side in sig.sides:
        score, out, ok = sig.arrays(1500, ds.n, side)
        for t in range(1500 + i, ds.n, 157):
            assert bool(ok[t - 1500]) == bool(sig.regime_ok(t, side))
            for s in ds.symbols:
                a, b = sig.entry_score(s, t, side), score[s][t - 1500]
                assert (a is None) == (b != b) and (a is None or abs(a - b) < 1e-12), (g['mode'], side, s, t)
                assert bool(out[s][t - 1500]) == bool(sig.exit_signal(s, t, side)); n += 1; yes += a is not None
assert n > 10000 and yes > 500, (n, yes)
""",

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
    g['short'] = i % 2 == 0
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

"paper trader makes the same trades as the backtest, buying and shorting": PRELUDE + """
import paper, ledger, learner, shutil
ds = synthetic_dataset(cfg); done = []
for i, (mode, short, trail) in enumerate([('breakout', False, True), ('breakout', True, True), ('trend', True, False), ('mean_reversion', True, True)]):
    for d in ('models', 'logs'): shutil.rmtree(d, ignore_errors=True)
    g = normalize(random_genome(random.Random(11))); g.update(mode=mode, short=short, trail=trail, don_len=30, mom_thresh=0.0, regime_filter=False,
        use_tp=True, tp_atr=4.0, sl_atr=2.0, max_hold=40, vol_filter=False, htf_filter=False, breadth_filter=False, fng_filter=False, max_atr_pct=1.0, rsi_max=95, rsi_entry=30)
    learner.save_json(learner.CHAMPION, {'genome': g, 'rules': 'test', 'promoted_at': 'T'})
    start = ds.n - 500
    st = paper.load_state(cfg); st['last_bar_ts'] = int(ds.ts[start - 1]); learner.save_json(paper.STATE, st)
    for k in range(start, ds.n):
        paper.step(truncated(ds, k + 1), cfg)
    bt = backtest(g, ds, start, ds.n, cfg['starting_capital'], cfg['fee_rate'], cfg['slippage'], record=True)
    pt = [r for r in ledger._read() if r['status'] == 'CLOSED']; st = paper.load_state(cfg)
    peq = st['cash'] + sum(paper.position_value(p, float(ds.c[s][-1])) for s, p in st['positions'].items())
    old = [t for t in bt['trade_list'] if t[7] != 'end']
    diff = abs(peq / bt['final_equity'] - 1); shorts = sum(r['side'] == 'SHORT' for r in pt)
    assert abs(len(pt) - len(old)) <= max(2, 0.1 * len(old)), f"{mode}: paper {len(pt)} trades vs backtest {len(old)}"
    assert abs(shorts - sum(t[8] < 0 for t in old)) <= max(2, 0.1 * len(old)) and (shorts > 5) == short, (mode, shorts)
    assert diff < 0.03, f"{mode}: paper equity {peq:.0f} vs backtest {bt['final_equity']:.0f} ({diff:.1%} apart)"
    done.append(f"{mode} {len(pt)}/{len(old)} trades, {shorts} short, {diff:.2%} apart")
print('paper vs backtest: ' + '; '.join(done))
""",

"a short earns when the price falls, loses when it rises, and pays every cost": PRELUDE + """
from strategy import SHORT_COST_PER_DAY, position_value, closing_value
def run(path, **kw):
    n = 400; c = np.full(n, 100.0); c[300:] = 90.0; c[301:] = path       # falls through the low at bar 300: short from bar 301
    o = np.r_[c[0], c[:-1]]; o[301] = 90.0
    d = Dataset({'BTC/USDT': pd.DataFrame({'ts': np.arange(n) * 14400000, 'open': o, 'high': np.maximum(o, c), 'low': np.minimum(o, c), 'close': c, 'volume': 1.0})}, '4h')
    g = normalize(random_genome(random.Random(0))); g.update(mode='breakout', don_len=10, mom_len=6, mom_thresh=-0.05, rsi_max=101, regime_filter=False,
        use_tp=False, trail=False, max_hold=5, sl_atr=50.0, vol_filter=False, htf_filter=False, breadth_filter=False, fng_filter=False, max_atr_pct=1.0, ema_slow=250, short=True)
    g.update(kw)
    return [t for t in backtest(g, d, 280, n, 10000, 0.001, 0.0005, record=True)['trade_list'] if t[8] < 0][0]
def expected(exit_px, bars):
    e, x = 90 * (1 - 0.0005), exit_px * (1 + 0.0005)
    q = (1 - 0.001) / e
    return q * (2 * e - x) - q * exit_px * SHORT_COST_PER_DAY / 6 * bars - q * x * 0.001 - 1
down, flat, up = run(81.0), run(90.0), run(99.0)
assert abs(down[6] - expected(81, 5)) < 1e-6 and 0.095 < down[6] < 0.1, down
assert abs(flat[6] - expected(90, 5)) < 1e-6 and -0.0035 < flat[6] < -0.003, flat
assert abs(up[6] - expected(99, 5)) < 1e-6 and -0.105 < up[6] < -0.1, up
stopped = run(99.0, sl_atr=1.0); assert stopped[7] == 'stop' and stopped[6] < 0, stopped
p = {'side': -1, 'qty': 1, 'entry': 100, 'held_cost': 0}
assert position_value(p, 250) == 0 and closing_value(p, 250, 0.001) == 0      # can never lose more than its stake
""",

"a missed 4-hour run does not skip a stop-loss, long or short": PRELUDE + """
import paper, ledger, learner
ds = synthetic_dataset(cfg)
g = normalize(random_genome(random.Random(11))); g.update(mode='breakout', short=True, don_len=30, mom_thresh=0.0, regime_filter=False, max_positions=3,
    trail=True, use_tp=False, sl_atr=1.5, max_hold=60, vol_filter=False, htf_filter=False, breadth_filter=False, max_atr_pct=1.0, rsi_max=95)
learner.save_json(learner.CHAMPION, {'genome': g, 'rules': 'test', 'promoted_at': 'T'})
start = ds.n - 700
st = paper.load_state(cfg); st['last_bar_ts'] = int(ds.ts[start - 1]); learner.save_json(paper.STATE, st)
k = start; missed = 0; checked = {1: 0, -1: 0}
while k < ds.n:                     # run only every 3rd candle, like a scheduler that skipped two runs
    before = {s: dict(p) for s, p in paper.load_state(cfg)['positions'].items()}
    prev_t = int(np.searchsorted(ds.ts, paper.load_state(cfg)['last_bar_ts']))
    paper.step(truncated(ds, k + 1), cfg)
    after = paper.load_state(cfg)['positions']
    for s, p in before.items():
        if s in after and after[s].get('opened_ts') == p.get('opened_ts'):
            lows, highs = ds.l[s][prev_t + 1:k + 1], ds.h[s][prev_t + 1:k + 1]
            if len(lows) and prev_t > np.searchsorted(ds.ts, p['opened_ts']):
                checked[p['side']] += 1
                missed += int(np.nanmin(lows) <= p['stop'] * 0.9999 if p['side'] > 0 else np.nanmax(highs) >= p['stop'] * 1.0001)
    k += 3
assert missed == 0, f"{missed} positions should already have been stopped out"
assert min(checked.values()) > 20, checked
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
assert abs(o['pnl_after_tax'] - (20 - 0.312 * 30)) < 1e-9 and ledger.after_tax([-5, -5]) == -10, 'wins are taxed, losses give nothing back'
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
        ex = explain.explain(g, ds, t, sig); explain.headline(ex)
        ok = {side: bool(sig.regime_ok(t, side)) for side in sig.sides}
        for side in sig.sides:
            assert all(m['ok'] for m in ex['market'] if m['side'] == side) == ok[side], (g['mode'], t, ex['market'])
        for c in ex['coins']:
            a = all(k['ok'] for k in c['checks']); b = sig.entry_score(c['coin'], t, c['side']) is not None
            assert a == b, (g['mode'], c); yes += b
            trade = any(ok[x] and sig.entry_score(c['coin'], t, x) is not None for x in sig.sides)
            assert trade == (ok[c['side']] and a), ('a possible trade is not shown', g['mode'], c)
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

"a coin whose candle is seconds late is waited for, not skipped": PRELUDE + """
import agent, data, market, paper, time
full = synthetic_dataset(cfg); naps = []; tries = []
time.sleep = naps.append; now = int(full.ts[-1]) + 4 * 3_600_000 + 61_000; time.time = lambda: now / 1000
def load(c):
    d = truncated(full, full.n); d.c = {s: v.copy() for s, v in d.c.items()}
    if len(tries) == 1: d.c['SOL/USDT'][-1] = np.nan
    if len(tries) == 2: d.ts = d.ts - 14_400_000
    return d
agent.update_all = lambda *a, **k: tries.append(1); agent.load_dataset = load; market.update_news = lambda: []
agent.upgrade_champion = lambda *a: None; agent.learn = lambda *a, **k: {}; agent.weekly_summary = lambda *a: None
seen = []; paper.step = lambda ds, c, p: seen.append(ds) or {'status': 'x', 'msg': 'ok'}
agent.agent_cycle(cfg)
assert len(tries) == 3 and naps == [30, 30] and seen[0].c['SOL/USDT'][-1] == seen[0].c['SOL/USDT'][-1], (tries, naps)
""",

"a trade is announced only after it is saved": PRELUDE + """
import paper, ledger, learner, notify
ds = synthetic_dataset(cfg); sent = []
g = normalize(random_genome(random.Random(11))); g.update(mode='breakout', short=True, don_len=10, mom_thresh=-0.05, rsi_max=101, regime_filter=False,
    vol_filter=False, htf_filter=False, breadth_filter=False, fng_filter=False, max_atr_pct=1.0)
learner.save_json(learner.CHAMPION, {'genome': g, 'rules': 'r', 'promoted_at': 'T'})
notify.send = lambda t: sent.append((t, len(paper.load_state(cfg)['positions'])))
real = paper.save_json; paper.save_json = lambda *a: (_ for _ in ()).throw(OSError('disk full'))
for k in range(ds.n - 60, ds.n):
    try: paper.step(truncated(ds, k + 1), cfg)
    except OSError: pass
assert not sent, 'announced a trade that was never saved'
paper.save_json = real
for k in range(ds.n - 60, ds.n): paper.step(truncated(ds, k + 1), cfg)
opened = [(t, n) for t, n in sent if 'BUY' in t or '>SHORT' in t]
assert len(opened) > 3 and all(n > 0 for t, n in opened), len(opened)
""",

"a crash in the cloud fails the run instead of looking green": PRELUDE + """
import agent
agent.agent_cycle = lambda *a, **k: (_ for _ in ()).throw(ConnectionError('Binance down'))
try: agent.cmd_paper(cfg, once=True)
except ConnectionError: pass
else: raise AssertionError('crash was hidden')
""",

"alerts: slowed down by Telegram means sent again, not lost": PRELUDE + """
import io, time, urllib.error, notify
os.environ.update(TELEGRAM_BOT_TOKEN='x', TELEGRAM_CHAT_ID='1'); calls = []; naps = []; time.sleep = naps.append
def fake(chat, text):
    calls.append(text)
    if len(calls) == 1: raise urllib.error.HTTPError('u', 429, 'slow', {}, io.BytesIO(b'{"description": "Too Many Requests", "parameters": {"retry_after": 7}}'))
    return True
notify._send_to = fake
assert notify.send('hello') and calls == ['hello', 'hello'] and naps == [8], (calls, naps)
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

"the two agents never touch each other's portfolio or records": PRELUDE + """
import subprocess, hashlib, glob, learner
code = '''
import json, os, random, sys
import paper, learner, agent, dashboard
from strategy import normalize, random_genome
from synthetic import synthetic_dataset, truncated
cfg = agent.load_cfg(); ds = synthetic_dataset(cfg)
g = normalize(random_genome(random.Random(11))); g.update(mode='breakout', don_len=10, mom_thresh=-0.05, rsi_max=101, regime_filter=False,
    vol_filter=False, htf_filter=False, breadth_filter=False, fng_filter=False, max_atr_pct=1.0)
learner.save_json(learner.CHAMPION, {'genome': g, 'rules': 'r', 'promoted_at': 'T'})
for k in range(ds.n - 60, ds.n): paper.step(truncated(ds, k + 1), cfg)
dashboard.build(cfg, ds)
'''
snap = lambda: {f: hashlib.md5(open(f, 'rb').read()).hexdigest() for f in glob.glob('**/*', recursive=True) if os.path.isfile(f) and '__pycache__' not in f and f != 'site/index.html'}   # the overview shows both
def go(p): subprocess.run([sys.executable, '-c', code], env={**os.environ, 'AGENT_PROFILE': p}, check=True)
go(''); a = snap(); go('twoway'); b = snap()
assert all(b[f] == h for f, h in a.items()), [f for f, h in a.items() if b.get(f) != h]
new = [f for f in b if f not in a]
assert new and all('twoway' in f.lower() for f in new), new
go(''); c = snap()
assert all(c[f] == b[f] for f in new), 'main agent changed the two-way agent'
page = open('site/index.html').read(); assert 'Two-way agent' in page and 'Main agent' in page and 'Main agent' in open('site/twoway.html').read()
""",

"each agent keeps its direction: only the two-way agent may short": PRELUDE + """
import learner
base = copy.deepcopy(cfg); ds = synthetic_dataset(cfg)
for name, want in (('', False), ('twoway', True)):
    c = copy.deepcopy(base)
    if name: c['learning'].update(c['profiles'][name]['learning'])
    c['learning'].update(population=16, generations=3, seed=1, workers=1, always_trade=True)
    if os.path.exists(learner.CHAMPION): os.remove(learner.CHAMPION); os.remove(learner.HOF)
    learner.learn(ds, c, verbose=False)
    gs = [learner.load_json(learner.CHAMPION, None)['genome']] + [h['genome'] for h in learner.load_json(learner.HOF, [])]
    assert len(gs) > 3 and all(g['short'] == want for g in gs), name
""",

"activity rule: long silent spells are measured and penalised": PRELUDE + """
from strategy import fitness, metrics
ds = synthetic_dataset(cfg); wk = 42
tr = lambda t: ('X', t, t + 1, 1, 1, 1.0, 0.01, 'x')
m = metrics(np.linspace(1e4, 1.1e4, wk * 10), [tr(500 + wk * i) for i in range(5)], ds, 1e4, start=500)
assert m['active_weeks'] == 0.5, m['active_weeks']
assert abs(fitness(m, 1, 1, .3) - fitness(m, 1, 1, .3, 0.9) - 2.0) < 1e-9
""",

"clock: checks every candle within minutes, even with late timers, slow runs, crashes and lost timers": PRELUDE + """
import due
from due import is_due, last_closed_open, next_timer, oldest_bar, until_ready, wait_ms
M = 60_000; step = 240 * M; base = 1796515200000
assert wait_ms(base + step - 10 * M, base - step, step) == 11 * M          # closes soon: wait for it
assert wait_ms(base + step - 60 * M, base - step, step) == 0               # too far away
assert next_timer(base + 3 * M, base - step, step) == 'wait-long' and next_timer(base + 3 * M, base - 2 * step, step) == 'wait-short'
for name, bar, want in (('', 9, 0), ('twoway', 5, 5)):
    os.makedirs(f'models/{name}', exist_ok=True); json.dump({'last_bar_ts': bar}, open(f'models/{name}/paper_state.json', 'w')); assert oldest_bar(cfg, '.') == want

rng = random.Random(4); late = []; runs = 0
for world in range(40):
    now = base + rng.randrange(step); last = base - 2 * step; timer = now; end = base + 60 * step
    cron = now + rng.randrange(2, 9) * 60 * M; first = True
    while now < end:
        now = max(now, min(timer, cron)); by_cron = cron <= timer                # whichever starts the agent next
        if by_cron: cron = now + rng.randrange(2, 9) * 60 * M                    # GitHub starts the schedule every few hours
        runs += 1
        w = wait_ms(now, last, step); worked = is_due(now, last, step) or w > 0
        if worked:
            now += max(w, 2 * M)                                                 # packages and checks run while it waits
            if rng.random() < 0.03: now += M                                     # this run crashed: nothing saved
            else:
                bar = last_closed_open(now, step); assert bar > last
                if not first: late.append((now - bar - step) / M)
                last = bar; first = False
                now += rng.choice([1, 1, 1, 2, 9, 16]) * M                       # a learning run takes longer
        if worked or timer <= now or by_cron and timer < now:
            wait = {'wait-long': due.LONG_MS, 'wait-short': due.SHORT_MS}[next_timer(now, last, step)]
            timer = now + wait + rng.choice([0, 0, 1, 2, 5]) * M                 # timers can fire a little late
            if rng.random() < 0.01: timer = end                                  # lost: the backup must restart the clock
late.sort()
on_time = sum(x <= 5 for x in late) / len(late)
assert len(late) > 40 * 55 and on_time > 0.9 and late[len(late) // 2] <= 2, (len(late), on_time, late[len(late) // 2])
print(f"paper clock: {len(late)} candles, {on_time:.0%} checked within 5 min of closing, typically {late[len(late) // 2]:.0f} min")
""",

"a run that queued behind another one starts from the newest memory": f"""
import os, re
p = {os.path.join(ROOT, ".github", "workflows", "agent.yml")!r}
if os.path.exists(p):       # otherwise the same candle is checked twice, trades are announced twice and saving fails
    assert re.search(r'uses: actions/checkout@v[0-9]+[ ]*[\\r\\n]+ +with:[ ]*[\\r\\n]+ +ref: main', open(p).read()), 'checkout needs ref: main'
""",

"dashboard builds without errors": PRELUDE + """
import dashboard
out = dashboard.build(cfg, synthetic_dataset(cfg))
html = open(out, encoding='utf-8').read()
assert '/*__DATA__*/' not in html and len(html) > 5000
html = open('site/index.html', encoding='utf-8').read(); assert '/*__DATA__*/' not in html and '"trend": [{' in html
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
