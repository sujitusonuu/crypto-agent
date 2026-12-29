"""Market data: download, cache and update OHLCV candles from Binance (Binance public REST API, standard library only)."""
import os
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
STABLES = {"USDT", "USDC", "FDUSD", "TUSD", "BUSD", "DAI", "USDP", "USDD", "EUR", "PYUSD", "USDE", "USD1"}


def tf_to_ms(tf: str) -> int:
    unit = tf[-1]
    n = int(tf[:-1])
    return n * {"m": 60_000, "h": 3_600_000, "d": 86_400_000, "w": 604_800_000}[unit]


def bars_per_day(tf: str) -> float:
    return 86_400_000 / tf_to_ms(tf)


class BinancePublic:
    """Minimal read-only Binance spot client using only the Python standard library.
    Public market data only - no API keys, cannot place orders."""
    # data-api.binance.vision is Binance's public market-data host and also works from cloud servers
    HOSTS = ["https://data-api.binance.vision", "https://api.binance.com"]

    def __init__(self):
        self.host = None

    def _get(self, path, params=None):
        import json
        import urllib.parse
        import urllib.request
        q = ("?" + urllib.parse.urlencode(params)) if params else ""
        hosts = sorted(self.HOSTS, key=lambda h: h != self.host)   # last good host first, then the backup
        last = None
        for h in hosts:
            for attempt in range(3):
                try:
                    req = urllib.request.Request(h + path + q, headers={"User-Agent": "crypto-agent/1.0"})
                    with urllib.request.urlopen(req, timeout=20) as r:
                        data = json.loads(r.read().decode())
                    self.host = h
                    time.sleep(0.15)  # stay far below Binance rate limits
                    return data
                except Exception as e:
                    last = e
                    time.sleep(1 + attempt)
        raise ConnectionError(f"Binance request failed ({path}): {last}")

    def fetch_ohlcv(self, symbol, timeframe, since=None, limit=1000):
        p = {"symbol": symbol.replace("/", ""), "interval": timeframe, "limit": limit}
        if since is not None:
            p["startTime"] = int(since)
        rows = self._get("/api/v3/klines", p)
        return [[int(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[5])] for r in rows]

    def fetch_tickers(self, symbols=None):
        rows = self._get("/api/v3/ticker/24hr")
        want = {s.replace("/", ""): s for s in symbols} if symbols else None
        out = {}
        for r in rows:
            if want is not None:
                if r["symbol"] in want:
                    out[want[r["symbol"]]] = {"last": float(r["lastPrice"]), "quoteVolume": float(r["quoteVolume"])}
            else:
                out[r["symbol"]] = {"last": float(r["lastPrice"]), "quoteVolume": float(r["quoteVolume"])}
        return out


def make_exchange(name: str = "binance"):
    if name != "binance":
        raise SystemExit("Only 'binance' is supported in this version.")
    return BinancePublic()


def auto_universe(ex, size: int = 10):
    """Top-N USDT spot pairs by 24h quote volume, excluding stablecoins and leveraged tokens."""
    info = ex._get("/api/v3/exchangeInfo")
    ok = {}
    for m in info["symbols"]:
        if m.get("status") != "TRADING" or m.get("quoteAsset") != "USDT" or not m.get("isSpotTradingAllowed", True):
            continue
        base = m["baseAsset"]
        if base in STABLES or base.endswith(("UP", "DOWN", "BULL", "BEAR")):
            continue
        ok[m["symbol"]] = f"{base}/USDT"
    tickers = ex.fetch_tickers()
    rows = sorted(((ok[s], t["quoteVolume"]) for s, t in tickers.items() if s in ok), key=lambda r: r[1], reverse=True)
    return [r[0] for r in rows[:size]]


def _path(symbol: str, tf: str) -> str:
    return os.path.join(DATA_DIR, f"{symbol.replace('/', '_')}_{tf}.csv")


def load_cached(symbol: str, tf: str) -> pd.DataFrame:
    p = _path(symbol, tf)
    if not os.path.exists(p):
        return pd.DataFrame(columns=["ts", "open", "high", "low", "close", "volume"])
    return pd.read_csv(p)


def update_symbol(ex, symbol: str, tf: str, start: str) -> pd.DataFrame:
    """Fetch any candles missing from the local cache. Drops the still-forming candle."""
    os.makedirs(DATA_DIR, exist_ok=True)
    df = load_cached(symbol, tf)
    step = tf_to_ms(tf)
    if len(df):
        since = int(df["ts"].iloc[-1]) + step
    else:
        since = int(datetime.fromisoformat(start).replace(tzinfo=timezone.utc).timestamp() * 1000)
    now = int(time.time() * 1000)
    new_rows = []
    while since < now - step:
        batch = ex.fetch_ohlcv(symbol, tf, since=since, limit=1000)
        if not batch:
            break
        new_rows.extend(batch)
        nxt = batch[-1][0] + step
        if nxt <= since:
            break
        since = nxt
        if len(batch) < 2:
            break
    if new_rows:
        nd = pd.DataFrame(new_rows, columns=["ts", "open", "high", "low", "close", "volume"])
        df = pd.concat([df, nd]).drop_duplicates("ts").sort_values("ts")
    # keep only fully closed candles
    df = df[df["ts"] + step <= now].reset_index(drop=True)
    df.to_csv(_path(symbol, tf), index=False)
    return df


def update_all(cfg, verbose=True):
    ex = make_exchange(cfg["exchange"])
    symbols = cfg["symbols"]
    if cfg.get("auto_universe"):
        symbols = auto_universe(ex, cfg.get("auto_universe_size", 10))
    out = {}
    for s in symbols:
        try:
            out[s] = update_symbol(ex, s, cfg["timeframe"], cfg["history_start"])
            if verbose:
                print(f"  {s:12s} {len(out[s]):6d} candles")
        except Exception as e:  # keep going if one symbol fails
            print(f"  {s:12s} FAILED: {e}")
    import market
    market.update_fng()
    return out


class Dataset:
    """Aligned OHLC arrays for a basket of symbols + an indicator cache."""

    def __init__(self, frames: dict, timeframe: str):
        self.timeframe = timeframe
        self.symbols = [s for s, f in frames.items() if len(f) > 50]
        idx = sorted(set().union(*[set(frames[s]["ts"].astype(np.int64)) for s in self.symbols]))
        self.ts = np.array(idx, dtype=np.int64)
        self.n = len(self.ts)
        self.o, self.h, self.l, self.c, self.v = {}, {}, {}, {}, {}
        for s in self.symbols:
            f = frames[s].copy()
            f["ts"] = f["ts"].astype(np.int64)
            f = f.set_index("ts").reindex(self.ts)
            self.o[s] = f["open"].to_numpy(float)
            self.h[s] = f["high"].to_numpy(float)
            self.l[s] = f["low"].to_numpy(float)
            self.c[s] = f["close"].to_numpy(float)
            self.v[s] = f["volume"].to_numpy(float) if "volume" in f else np.ones(self.n)
        self.regime_symbol = "BTC/USDT" if "BTC/USDT" in self.symbols else self.symbols[0]
        self.ext = {}      # outside data aligned to candles, e.g. "fng" (Fear & Greed)
        self._cache = {}

    # ---- indicators (all causal: value at t uses data up to and including t) ----
    def ind(self, sym, name, n):
        key = (sym, name, n)
        v = self._cache.get(key)
        if v is not None:
            return v
        c = pd.Series(self.c[sym])
        if name == "ema":
            v = c.ewm(span=n, adjust=False, min_periods=n).mean().to_numpy()
        elif name == "roc":
            v = (c / c.shift(n) - 1).to_numpy()
        elif name == "rsi":
            d = c.diff()
            up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
            dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
            v = (100 - 100 / (1 + up / dn.replace(0, np.nan))).fillna(100).to_numpy()
        elif name == "atr":
            h, l = pd.Series(self.h[sym]), pd.Series(self.l[sym])
            pc = c.shift(1)
            tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
            v = tr.ewm(alpha=1 / n, adjust=False, min_periods=n).mean().to_numpy()
        elif name == "volratio":  # this bar's volume / average volume of the last n bars
            vol = pd.Series(self.v[sym])
            v = (vol / vol.rolling(n, min_periods=n).mean().replace(0, np.nan)).to_numpy()
        elif name == "donhi":  # highest high of the PREVIOUS n bars
            v = pd.Series(self.h[sym]).rolling(n).max().shift(1).to_numpy()
        elif name == "donlo":  # lowest low of the PREVIOUS n bars
            v = pd.Series(self.l[sym]).rolling(n).min().shift(1).to_numpy()
        else:
            raise ValueError(name)
        self._cache[key] = v
        return v

    def breadth(self, n):
        """Share of coins (with data) whose close is above their own EMA(n), per bar."""
        key = ("*", "breadth", n)
        v = self._cache.get(key)
        if v is None:
            above = np.zeros(self.n)
            count = np.zeros(self.n)
            for s in self.symbols:
                c, e = self.c[s], self.ind(s, "ema", n)
                ok = ~(np.isnan(c) | np.isnan(e))
                count += ok
                above += ok & (c > e)
            v = np.where(count > 0, above / np.maximum(count, 1), np.nan)
            self._cache[key] = v
        return v

    def date(self, i):
        return datetime.fromtimestamp(self.ts[i] / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M")

    def index_days_back(self, days):
        """Index of the first bar that is "days" before the last bar."""
        cutoff = self.ts[-1] - int(days * 86_400_000)
        return int(np.searchsorted(self.ts, cutoff))


def load_dataset(cfg, refresh=False):
    if refresh:
        frames = update_all(cfg)
    else:
        frames = {}
        symbols = cfg["symbols"]
        if cfg.get("auto_universe") and os.path.isdir(DATA_DIR):
            suffix = f"_{cfg['timeframe']}.csv"
            symbols = [f[:-len(suffix)].replace("_", "/") for f in os.listdir(DATA_DIR) if f.endswith(suffix)]
        for s in symbols:
            f = load_cached(s, cfg["timeframe"])
            if len(f):
                frames[s] = f
        if not frames:
            raise SystemExit("No cached data. Run:  python agent.py fetch")
    import market
    ds = Dataset(frames, cfg["timeframe"])
    ds.ext["fng"] = market.align_fng(ds.ts, market.load_fng())
    return ds
