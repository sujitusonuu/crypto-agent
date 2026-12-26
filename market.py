"""Outside market information.

1) Crypto Fear & Greed Index (alternative.me) - daily 0-100 sentiment score with history back to 2018.
   Stored in data/fear_greed.csv. The strategy can LEARN to use it (gene 'fng_filter'), and because it has
   history it is backtested like any other signal. To avoid look-ahead, a candle only sees the PREVIOUS
   day's value.

2) News headlines (Cointelegraph, Decrypt, CryptoSlate, The Block RSS). There is no free headline history, so news is
   not backtested. It is used only as a cautious safety rule: no new BUY of a coin that has a fresh
   risk headline (hack, exploit, delisting, lawsuit, ...). Saved to logs/news.json for alerts/dashboard.
"""
import json
import os
import re
import time
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
FNG_FILE = os.path.join(ROOT, "data", "fear_greed.csv")
NEWS_FILE = os.path.join(ROOT, "logs", "news.json")
UA = {"User-Agent": "Mozilla/5.0 (crypto-agent; +https://github.com)"}

FEEDS = ["https://cointelegraph.com/rss", "https://decrypt.co/feed",
         "https://cryptoslate.com/feed/", "https://www.theblock.co/rss.xml"]
COIN_WORDS = {
    "BTC/USDT": ["bitcoin", "btc"], "ETH/USDT": ["ethereum", "ether", "eth"], "BNB/USDT": ["bnb"],
    "SOL/USDT": ["solana"], "XRP/USDT": ["xrp", "ripple"], "DOGE/USDT": ["dogecoin", "doge"],
    "ADA/USDT": ["cardano"], "TRX/USDT": ["tron", "trx"], "AVAX/USDT": ["avalanche", "avax"],
    "LINK/USDT": ["chainlink"],
}
RISK_WORDS = ["hack", "hacked", "hackers", "exploit", "drain", "exploited", "drained", "breach", "stolen", "delist", "delisting",
              "lawsuit", "sues", "sued", "charges", "charged", "ban", "banned", "bans", "insolvent", "insolvency",
              "bankrupt", "bankruptcy", "halts", "halted", "suspends withdrawals", "outage", "rug pull", "depeg",
              "crash", "plunge", "liquidations"]
GOOD_WORDS = ["etf approval", "approved", "approves", "partnership", "upgrade", "listing", "adoption", "surge",
              "rally", "record high", "all-time high", "inflows"]


def _get(url, timeout=20):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


# ---------------------------------------------------------------- Fear & Greed
def update_fng():
    """Download the index history (all of it the first time, recent days afterwards)."""
    os.makedirs(os.path.dirname(FNG_FILE), exist_ok=True)
    have = load_fng()
    limit = 0 if len(have) < 100 else 30
    try:
        data = json.loads(_get(f"https://api.alternative.me/fng/?limit={limit}").decode())["data"]
    except Exception as e:
        print("  fear & greed: download failed -", type(e).__name__)
        return have
    for d in data:
        day = datetime.fromtimestamp(int(d["timestamp"]), tz=timezone.utc).strftime("%Y-%m-%d")
        have[day] = int(d["value"])
    with open(FNG_FILE, "w") as f:
        f.write("date,value\n")
        for day in sorted(have):
            f.write(f"{day},{have[day]}\n")
    return have


def load_fng():
    out = {}
    if os.path.exists(FNG_FILE):
        with open(FNG_FILE) as f:
            next(f, None)
            for line in f:
                d, v = line.strip().split(",")
                out[d] = int(v)
    return out


def fng_label(v):
    if v is None:
        return "unknown"
    return ("Extreme Fear" if v < 25 else "Fear" if v < 45 else "Neutral" if v <= 55
            else "Greed" if v <= 75 else "Extreme Greed")


def align_fng(ts_ms, fng):
    """Value seen by each candle = the PREVIOUS UTC day's index (no look-ahead)."""
    out = np.full(len(ts_ms), np.nan)
    if not fng:
        return out
    days = np.array(ts_ms, dtype=np.int64) // 86_400_000 - 1
    lookup = {int(datetime.strptime(d, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp() // 86400): v
              for d, v in fng.items()}
    for i, d in enumerate(days):
        v = lookup.get(int(d))
        if v is not None:
            out[i] = v
    return out


# ---------------------------------------------------------------- News
def _words(text):
    return " " + re.sub(r"[^a-z0-9 ]+", " ", text.lower()) + " "


def classify(title):
    w = _words(title)
    coins = [c for c, keys in COIN_WORDS.items() if any(f" {k} " in w for k in keys)]
    risk = [k for k in RISK_WORDS if f" {k} " in w]
    good = [k for k in GOOD_WORDS if f" {k} " in w]
    return coins, risk, good


def update_news(max_age_h=48):
    items = []
    for url in FEEDS:
        try:
            root = ET.fromstring(_get(url))
        except Exception as e:
            print(f"  news: {url.split('/')[2]} failed -", type(e).__name__)
            continue
        for it in root.iter("item"):
            title = (it.findtext("title") or "").strip()
            link = (it.findtext("link") or "").strip()
            try:
                when = parsedate_to_datetime(it.findtext("pubDate") or "").astimezone(timezone.utc)
            except Exception:
                continue
            if not title or (datetime.now(timezone.utc) - when).total_seconds() > max_age_h * 3600:
                continue
            coins, risk, good = classify(title)
            items.append({"time": when.strftime("%Y-%m-%d %H:%M"), "ts": int(when.timestamp()), "title": title,
                          "link": link, "source": url.split("/")[2].replace("www.", ""),
                          "coins": coins, "risk": risk, "good": good})
    if not items and os.path.exists(NEWS_FILE):
        return load_news()            # keep the last good copy if every feed failed
    seen, uniq = set(), []
    for it in sorted(items, key=lambda x: x["ts"], reverse=True):
        k = it["title"].lower()
        if k not in seen:
            seen.add(k)
            uniq.append(it)
    os.makedirs(os.path.dirname(NEWS_FILE), exist_ok=True)
    with open(NEWS_FILE, "w") as f:
        json.dump({"updated": int(time.time()), "items": uniq[:120]}, f, indent=1)
    return uniq


def load_news():
    if not os.path.exists(NEWS_FILE):
        return []
    with open(NEWS_FILE) as f:
        return json.load(f).get("items", [])


def risk_headlines(coin, hours=24, news=None):
    """Recent headlines that name this coin together with a risk word."""
    news = load_news() if news is None else news
    cutoff = time.time() - hours * 3600
    return [n for n in news if coin in n["coins"] and n["risk"] and n["ts"] >= cutoff]
