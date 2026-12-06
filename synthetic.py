"""Synthetic market generator for offline testing (regime-switching random walks)."""
import copy

import numpy as np
import pandas as pd

from data import Dataset, tf_to_ms


def synthetic_dataset(cfg, years=4, seed=1):
    rng = np.random.default_rng(seed)
    step = tf_to_ms(cfg["timeframe"])
    n = int(years * 365 * 86_400_000 / step)
    ts = 1_609_459_200_000 + np.arange(n) * step
    # shared market factor with bull/bear regimes
    regime = np.repeat(rng.choice([-1, 0, 1], size=n // 300 + 1, p=[0.3, 0.3, 0.4]), 300)[:n]
    mkt = regime * 0.0012 + rng.normal(0, 0.012, n)
    frames = {}
    for i, s in enumerate(cfg["symbols"]):
        beta = 0.8 + 0.6 * rng.random()
        idio = rng.normal(0, 0.008 + 0.01 * rng.random(), n)
        r = beta * mkt + idio
        close = 100 * (i + 1) * np.exp(np.cumsum(r))
        openp = np.r_[close[0], close[:-1]]
        rng_hl = np.abs(rng.normal(0, 0.008, n)) * close
        high = np.maximum(openp, close) + rng_hl
        low = np.minimum(openp, close) - rng_hl
        start = 0 if i < 7 else int(rng.integers(200, 1500))   # some coins list later
        frames[s] = pd.DataFrame({"ts": ts[start:], "open": openp[start:], "high": high[start:],
                                  "low": low[start:], "close": close[start:],
                                  "volume": np.exp(rng.normal(0, 0.5, n))[start:] * (1 + np.abs(r)[start:] * 50)})
    ds = Dataset(frames, cfg["timeframe"])
    # synthetic sentiment that loosely follows the market regime (0-100)
    ds.ext["fng"] = np.clip(50 + 30 * np.tanh(np.cumsum(mkt) * 8 - np.convolve(np.cumsum(mkt) * 8, np.ones(180) / 180, "same"))
                            + rng.normal(0, 6, n), 0, 100).round()
    return ds


def truncated(ds, upto):
    """Copy of dataset with only the first "upto" bars (simulates time passing)."""
    d = copy.copy(ds)
    d.ts = ds.ts[:upto]
    d.n = upto
    d.o = {s: v[:upto] for s, v in ds.o.items()}
    d.h = {s: v[:upto] for s, v in ds.h.items()}
    d.l = {s: v[:upto] for s, v in ds.l.items()}
    d.c = {s: v[:upto] for s, v in ds.c.items()}
    d.v = {s: v[:upto] for s, v in ds.v.items()}
    d.ext = {k: v[:upto] for k, v in ds.ext.items()}
    d._cache = {}
    return d
