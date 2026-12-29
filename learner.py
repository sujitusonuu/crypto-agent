"""Self-learning engine.

Each learning cycle:
  1. Splits recent history into a TRAINING window (several walk-forward folds)
     and a HOLDOUT window the search never sees.
  2. Evolves a population of strategy genomes (genetic algorithm), seeded with the
     current champion and the best strategies remembered from earlier cycles.
     Fitness = average fold score minus a penalty for inconsistency across folds.
  3. Tests the best few challengers on the holdout, alongside the current champion.
  4. Promotes a challenger ONLY if it beats the champion on the unseen holdout
     by a margin and is itself profitable there. Otherwise the champion stays.
  5. Writes what it tried, what it learned and why it decided, to the journal.
"""
import json
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone

import numpy as np

from profile_paths import LOG_DIR, MODEL_DIR
from strategy import GENE_SPACE, backtest, crossover, describe, fitness, mutate, normalize, random_genome, repair

ROOT = os.path.dirname(os.path.abspath(__file__))
CHAMPION = os.path.join(MODEL_DIR, "champion.json")
HOF = os.path.join(MODEL_DIR, "hall_of_fame.json")
JOURNAL = os.path.join(LOG_DIR, "learning_journal.jsonl")

_W = {}  # worker globals


def _init_worker(ds, folds, cfg):
    _W["ds"], _W["folds"], _W["cfg"] = ds, folds, cfg


def _eval(g):
    ds, folds, cfg = _W["ds"], _W["folds"], _W["cfg"]
    L = cfg["learning"]
    per_fold_min = max(3, L["min_trades"] // len(folds))
    scores, ms = [], []
    for a, b in folds:
        m = backtest(g, ds, a, b, cfg["starting_capital"], cfg["fee_rate"], cfg["slippage"])
        scores.append(fitness(m, per_fold_min, L["win_rate_weight"], L["max_drawdown_cap"], L.get("min_active_weeks", 0)))
        ms.append(m)
    fit = float(np.mean(scores) - 0.5 * np.std(scores))
    agg = {k: float(np.mean([min(m[k], 10.0) for m in ms])) for k in ("sharpe", "win_rate", "profit_factor", "max_drawdown", "total_return")}
    agg["trades"] = int(sum(m["trades"] for m in ms))
    return fit, agg


def now_iso():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def load_json(path, default):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return default


def save_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, default=float)
    os.replace(tmp, path)


def journal(entry):
    os.makedirs(LOG_DIR, exist_ok=True)
    entry = {"time": now_iso(), **entry}
    with open(JOURNAL, "a") as f:
        f.write(json.dumps(entry, default=float) + "\n")


def gene_diff(a, b):
    out = []
    for k in GENE_SPACE:
        if a.get(k) != b.get(k):
            out.append(f"{k}: {a.get(k)} -> {b.get(k)}")
    return out


def splits(ds, L):
    hold_start = ds.index_days_back(L["holdout_days"])
    train_start = max(300, ds.index_days_back(L["holdout_days"] + L["train_days"]))
    if hold_start - train_start < 600:
        raise SystemExit("Not enough history for the configured train/holdout windows.")
    edges = np.linspace(train_start, hold_start, L["folds"] + 1).astype(int)
    folds = [(int(edges[i]), int(edges[i + 1])) for i in range(L["folds"])]
    return folds, (hold_start, ds.n)


def holdout_eval(g, ds, hold, cfg):
    L = cfg["learning"]
    m = backtest(g, ds, hold[0], hold[1], cfg["starting_capital"], cfg["fee_rate"], cfg["slippage"])
    min_tr = max(L.get("min_holdout_trades", 12), int(L["min_trades"] * L["holdout_days"] / L["train_days"]))
    m["score"] = fitness(m, min_tr, L["win_rate_weight"], L["max_drawdown_cap"], L.get("min_active_weeks", 0))
    return m


def upgrade_champion(ds, cfg):
    """Bring a saved strategy up to the current rules (e.g. no coin limit) and re-test it, so its figures stay true."""
    champ = load_json(CHAMPION, None)
    if not champ or champ["genome"] == normalize(champ["genome"]):
        return False
    champ["genome"] = normalize(champ["genome"])
    champ["rules"] = describe(champ["genome"])
    m = holdout_eval(champ["genome"], ds, splits(ds, cfg["learning"])[1], cfg)
    champ["holdout"] = {k: m[k] for k in ("total_return", "sharpe", "max_drawdown", "trades", "win_rate", "profit_factor", "score")}
    champ.pop("holdout_latest", None)
    save_json(CHAMPION, champ)
    journal({"event": "note", "detail": "saved strategy updated to the current rules: " + champ["rules"]})
    return True


def learn(ds, cfg, reason="scheduled", verbose=True):
    L = cfg["learning"]
    rng = random.Random(L.get("seed"))
    folds, hold = splits(ds, L)
    champ = load_json(CHAMPION, None)
    hof = load_json(HOF, [])
    if champ:
        champ["genome"] = normalize(champ["genome"])   # upgrade strategies saved by older versions
    for h in hof:
        h["genome"] = normalize(h["genome"])

    if verbose:
        print(f"Learning cycle ({reason})")
        print(f"  training {ds.date(folds[0][0])} -> {ds.date(folds[-1][1]-1)} in {len(folds)} folds; "
              f"holdout {ds.date(hold[0])} -> {ds.date(hold[1]-1)}")

    # --- seed population: memory first, then random exploration
    pop = []
    if champ:
        pop.append(champ["genome"])
        pop += [mutate(champ["genome"], 0.3, rng) for _ in range(3)]
    pop += [h["genome"] for h in hof[:6]]
    while len(pop) < L["population"]:
        pop.append(random_genome(rng))

    # rules this agent may not change, e.g. whether it may short (config.json)
    locked = L.get("locked", {})
    pop = [repair({**normalize(g), **locked}) for g in pop]

    workers = L.get("workers") or max(1, (os.cpu_count() or 2) - 1)
    t0 = time.time()
    scored = {}
    best_hist = []
    ex = ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(ds, folds, cfg)) if workers > 1 else None
    if ex is None:
        _init_worker(ds, folds, cfg)
    try:
        for gen in range(L["generations"]):
            todo = [g for g in pop if json.dumps(g, sort_keys=True) not in scored]
            res = list(ex.map(_eval, todo, chunksize=2)) if ex else [_eval(g) for g in todo]
            for g, r in zip(todo, res):
                scored[json.dumps(g, sort_keys=True)] = (r[0], r[1], g)
            ranked = sorted((scored[json.dumps(g, sort_keys=True)] for g in pop), key=lambda x: x[0], reverse=True)
            best_hist.append(ranked[0][0])
            if verbose:
                b = ranked[0][1]
                print(f"  gen {gen+1:2d}/{L['generations']}  best fitness {ranked[0][0]:6.2f}  "
                      f"(sharpe {b['sharpe']:.2f}, win {b['win_rate']:.0%}, PF {b['profit_factor']:.2f}, trades {b['trades']})")
            # next generation: elitism + tournament selection + crossover + mutation
            elite = [r[2] for r in ranked[:4]]
            nxt = list(elite)

            def pick():
                c = rng.sample(ranked, 3)
                return max(c, key=lambda x: x[0])[2]
            while len(nxt) < L["population"] - 4:
                nxt.append(mutate(crossover(pick(), pick(), rng), 0.2, rng))
            nxt += [random_genome(rng) for _ in range(4)]   # keep exploring
            pop = [repair({**g, **locked}) for g in nxt]
    finally:
        if ex:
            ex.shutdown()

    allr = sorted(scored.values(), key=lambda x: x[0], reverse=True)
    # unique top challengers
    top, seen = [], set()
    for f, agg, g in allr:
        key = json.dumps(g, sort_keys=True)
        if champ and key == json.dumps(champ["genome"], sort_keys=True):
            continue
        if key not in seen:
            seen.add(key)
            top.append((f, agg, g))
        if len(top) == 3:
            break

    # --- the unseen-data test
    champ_hold = holdout_eval(champ["genome"], ds, hold, cfg) if champ else None
    chall = [(holdout_eval(g, ds, hold, cfg), f, agg, g) for f, agg, g in top]
    chall.sort(key=lambda x: x[0]["score"], reverse=True)
    hm, train_fit, train_agg, best = chall[0]

    margin = L["promotion_margin"]
    if champ is None:
        promote = hm["total_return"] > -0.05 and hm["profit_factor"] >= 0.9 and hm["trades"] >= L.get("min_holdout_trades", 12)
        why = "first strategy" if promote else "no candidate was acceptable on unseen data"
        if not promote and L.get("always_trade"):      # this agent exists to collect paper trades
            promote, why = True, "first strategy, adopted to collect paper trades although it did NOT pass the unseen-data test"
    else:
        champ_train = scored.get(json.dumps(champ["genome"], sort_keys=True), (float("-inf"),))[0]
        beats = hm["score"] > champ_hold["score"] + margin and train_fit >= champ_train
        profitable = hm["total_return"] > 0 and hm["profit_factor"] > 1.0
        enough = hm["trades"] >= L.get("min_holdout_trades", 12)
        promote = beats and profitable and enough
        if promote:
            why = f"challenger beat champion on unseen data (score {hm['score']:.2f} vs {champ_hold['score']:.2f})"
        elif not beats:
            why = (f"champion still better/equal (unseen data {champ_hold['score']:.2f} vs {hm['score']:.2f}, "
                   f"training {champ_train:.2f} vs {train_fit:.2f})")
        elif not enough:
            why = f"challenger made only {hm['trades']} trades on unseen data - too few to trust"
        else:
            why = "challenger scored higher but was not profitable on unseen data"

    # --- remember the best ideas (hall of fame)
    for f, agg, g in allr[:5]:
        hof.append({"genome": g, "train_fitness": f, "found": now_iso()})
    uniq, seen = [], set()
    for h in sorted(hof, key=lambda x: x["train_fitness"], reverse=True):
        k = json.dumps(h["genome"], sort_keys=True)
        if k not in seen:
            seen.add(k)
            uniq.append(h)
    save_json(HOF, uniq[:15])

    def slim(m):
        return {k: m[k] for k in ("total_return", "sharpe", "max_drawdown", "trades", "win_rate", "profit_factor", "score") if k in m} if m else None

    entry = {
        "event": "learning_cycle", "reason": reason, "promoted": bool(promote), "decision": why,
        "evaluated": len(scored), "minutes": round((time.time() - t0) / 60, 1),
        "fitness_by_generation": [round(x, 3) for x in best_hist],
        "challenger": {"rules": describe(best), "train": train_agg, "holdout": slim(hm)},
        "champion_holdout": slim(champ_hold),
        "changes": gene_diff(champ["genome"], best) if champ else [],
    }
    if promote:
        history = (champ or {}).get("history", [])
        if champ:
            history.append({k: champ[k] for k in ("promoted_at", "rules", "holdout")})
        save_json(CHAMPION, {"genome": best, "rules": describe(best), "promoted_at": now_iso(),
                             "holdout": slim(hm), "train": train_agg, "history": history[-20:]})
    elif champ:
        champ["last_reviewed"] = now_iso()
        champ["holdout_latest"] = slim(champ_hold)
        save_json(CHAMPION, champ)
    journal(entry)

    if verbose:
        print(f"\n  Best challenger: {describe(best)}")
        print(f"  Holdout: return {hm['total_return']:.1%}, sharpe {hm['sharpe']:.2f}, win {hm['win_rate']:.0%}, "
              f"PF {hm['profit_factor']:.2f}, max DD {hm['max_drawdown']:.1%}, trades {hm['trades']}")
        if champ_hold:
            print(f"  Champion holdout: return {champ_hold['total_return']:.1%}, sharpe {champ_hold['sharpe']:.2f}, "
                  f"win {champ_hold['win_rate']:.0%}")
        print(f"  Decision: {'PROMOTED' if promote else 'KEPT CHAMPION' if champ else 'NO STRATEGY YET'} - {why}")
    return entry
