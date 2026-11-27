"""Offline validation that mimics eval.score_run(): train on everything before
as_of - 14 days and test on the last 14 days of the published data.

    python -m src.evaluate                       # DB data, config.yaml
    python -m src.evaluate --source synthetic    # no DB needed
    python -m src.evaluate --set u2i.w_pop=0.5 --grid i2i.w_coview=0,0.5,1
"""
from __future__ import annotations

import argparse
import itertools
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from dataclasses import replace

from .config import apply_overrides, load_config
from .data import Data, k_from, load_db, make_synthetic, to_ts
from .models import run_all


# ------------------------------------------------------------------ metrics
def dcg(gains: list[float]) -> float:
    return float(sum(g / np.log2(i + 2) for i, g in enumerate(gains)))


def ndcg_recall(recs: dict, rel: dict, k: int = 10, graded: bool = True) -> tuple[float, float]:
    """recs: key -> ranked item list; rel: key -> {item: weight}. Averages over keys of rel.
    graded: gain = 2^w - 1 (task A); otherwise gain = 1 (task B)."""
    if not rel:
        return 0.0, 0.0
    nd, rc = [], []
    for key, items in rel.items():
        g = {i: (2.0 ** w - 1) if graded else 1.0 for i, w in items.items()}
        top = list(recs.get(key, []))[:k]
        ideal = dcg(sorted(g.values(), reverse=True)[:k])
        nd.append(dcg([g.get(i, 0.0) for i in top]) / ideal if ideal > 0 else 0.0)
        rc.append(sum(i in g for i in top) / len(g))
    return float(np.mean(nd)), float(np.mean(rc))


# Relevance weights of the metric (TZ). Fixed on purpose: model weights in config.event_weights
# must not change the ruler we measure with.
EVAL_WEIGHTS = {"view": 1, "wishlist": 2, "add_to_cart": 3, "cart": 3, "purchase": 4}


def u2i_truth(train: pd.DataFrame, test: pd.DataFrame, weights: dict = EVAL_WEIGHTS,
              include_seen: bool = False) -> dict:
    """Items a user touched in test (by default only items not seen in train); value = max event weight.
    include_seen=True: also count returns to already seen items (what we do not know about eval.score_run)."""
    t = test.assign(w=test.event_type.map(weights).fillna(1))
    if not include_seen:
        seen = set(zip(train.user_id, train.product_id))
        t = t[[(u, p) not in seen for u, p in zip(t.user_id, t.product_id)]]
    g = t.groupby(["user_id", "product_id"])["w"].max().reset_index()
    return {u: dict(zip(d.product_id, d.w)) for u, d in g.groupby("user_id")}


def i2i_truth(test: pd.DataFrame) -> dict:
    """target -> other items seen in the same test session."""
    s = test[["session_id", "product_id"]].drop_duplicates()
    pairs = s.merge(s, on="session_id")
    pairs = pairs[pairs.product_id_x != pairs.product_id_y]
    return {t: {i: 1 for i in d.product_id_y} for t, d in pairs.groupby("product_id_x")}


def as_lists(df: pd.DataFrame, key: str, item: str) -> dict:
    df = df.sort_values([key, "rank"])
    return {k: list(d[item]) for k, d in df.groupby(key)}


def recall_subset(recs: dict, rel: dict, items: set, k: int = 10) -> float:
    """Micro recall over relevant (key, item) pairs where item is in `items`."""
    hit = tot = 0
    for key, r in rel.items():
        sub = [i for i in r if i in items]
        if not sub:
            continue
        top = set(recs.get(key, [])[:k])
        tot += len(sub); hit += sum(i in top for i in sub)
    return hit / tot if tot else float("nan")


# ------------------------------------------------------------------ protocol
def offline_eval(data: Data, cfg: dict, verbose: bool = True, details: dict | None = None) -> dict:
    """details: optional dict that receives per-key data for error analysis (src.error_analysis)."""
    o = cfg["offline"]
    rng = np.random.default_rng(o["seed"])
    k = k_from(data, cfg)
    end = to_ts(data.meta["as_of"], end_of_day=True)
    cutoff = end - pd.Timedelta(days=cfg.get("test_days", 14))
    train = data.until(cutoff)
    test = data.events[(data.events.event_ts >= cutoff) & (data.events.event_ts < end)]

    hidden: set = set()
    if o.get("hide_items_frac", 0) > 0:   # cold-start test: pretend some items are brand new
        with_hist = train.events.product_id.unique()
        hidden = set(rng.choice(with_hist, int(len(with_hist) * o["hide_items_frac"]), replace=False))
        train = replace(train, events=train.events[~train.events.product_id.isin(hidden)])

    rel_u = u2i_truth(train.events, test, EVAL_WEIGHTS, include_seen=o.get("truth_include_seen", False))
    users = np.array(sorted(rel_u))
    if len(users) > o["n_users"]:
        users = np.sort(rng.choice(users, o["n_users"], replace=False))
    rel_u = {u: rel_u[u] for u in users}
    # i2i targets mimic raw.test_items: the same share of new items (no history before cutoff)
    rel_i = i2i_truth(test)
    hist = set(train.events.product_id.unique())
    cand_new = np.array(sorted(t for t in rel_i if t not in hist))
    cand_old = np.array(sorted(t for t in rel_i if t in hist))
    share = float(data.test_items.is_new.mean()) if len(data.test_items) else o.get("new_targets_share", 0.38)
    n = min(o["n_i2i_targets"], len(rel_i))
    n_new = min(len(cand_new), int(round(n * share)))
    n_old = min(len(cand_old), n - n_new)
    targets = np.sort(np.concatenate([rng.choice(cand_new, n_new, replace=False) if n_new else [],
                                      rng.choice(cand_old, n_old, replace=False) if n_old else []]).astype(int))
    rel_i = {t: rel_i[t] for t in targets}

    t0 = time.time()
    u2i, i2i, ctx = run_all(train, cfg, cutoff, users, targets, k, catalog_until=end)
    elapsed = time.time() - t0
    ru, ri = as_lists(u2i, "user_id", "product_id"), as_lists(i2i, "product_id", "similar_id")

    n_train = train.events.groupby("user_id").size()
    cold = {u for u in users if n_train.get(u, 0) <= 3}
    new_items = set(ctx.space.ids[ctx.is_new]) | hidden
    u_nd, u_rc = ndcg_recall(ru, rel_u, k, graded=True)
    i_nd, i_rc = ndcg_recall(ri, rel_i, k, graded=False)
    new_t = {t for t in targets if t not in hist}
    res = dict(
        score=0.7 * u_nd + 0.3 * i_nd,
        u2i_ndcg_at_10=u_nd, u2i_recall_at_10=u_rc,
        u2i_recall_warm=ndcg_recall(ru, {u: r for u, r in rel_u.items() if u not in cold}, k)[1],
        u2i_recall_cold_users=ndcg_recall(ru, {u: r for u, r in rel_u.items() if u in cold}, k)[1],
        u2i_recall_new_items=recall_subset(ru, rel_u, new_items, k),
        i2i_ndcg_at_10=i_nd, i2i_recall_at_10=i_rc,
        i2i_ndcg_new=ndcg_recall(ri, {t: r for t, r in rel_i.items() if t in new_t}, k, graded=False)[0],
        i2i_ndcg_old=ndcg_recall(ri, {t: r for t, r in rel_i.items() if t not in new_t}, k, graded=False)[0],
        u2i_users_covered=len(ru) / max(1, len(users)),
        new_items_share_in_recs=float(u2i.product_id.isin(new_items).mean()) if len(u2i) else 0.0,
        n_users=len(users), n_cold=len(cold), n_targets=len(targets), n_new_targets=len(new_t), k=k,
        test_window=f"{cutoff.date()}..{(end - pd.Timedelta(days=1)).date()}", seconds=round(elapsed, 1),
    )
    if details is not None:
        details.update(train=train, ru=ru, ri=ri, rel_u=rel_u, rel_i=rel_i, users=users, targets=targets,
                       new_targets=new_t, cold=cold, k=k, products=data.products)
    if verbose:
        for k, v in res.items():
            print(f"  {k:26s} {v:.4f}" if isinstance(v, float) else f"  {k:26s} {v}")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--source", choices=["db", "synthetic"], default="db")
    ap.add_argument("--set", action="append", default=[], help="override, e.g. u2i.w_pop=0.4")
    ap.add_argument("--grid", action="append", default=[], help="grid, e.g. u2i.w_pop=0,0.2,0.4")
    ap.add_argument("--sweep", action="append", default=[],
                    help="one parameter at a time from the base config, e.g. u2i.w_pop=0.1,1")
    ap.add_argument("--quiet", action="store_true", help="only the final table")
    ap.add_argument("--out", default="reports/offline_results.csv")
    a = ap.parse_args(argv)

    cfg = load_config(a.config, a.set)
    data = make_synthetic() if a.source == "synthetic" else load_db(cfg, verbose=True)
    keys = [g.split("=")[0] for g in a.grid]
    values = [g.split("=", 1)[1].split(",") for g in a.grid]
    runs = [[f"{k}={v}" for k, v in zip(keys, combo)] for combo in itertools.product(*values)] if a.grid else [[]]
    if a.sweep:   # base config first, then each value of each parameter alone
        runs = [[]] + [[f"{g.split('=')[0]}={v}"] for g in a.sweep for v in g.split("=", 1)[1].split(",")]
    rows = []
    for ov in runs:
        print("==", " ".join(a.set + ov) or "config.yaml")
        res = offline_eval(data, apply_overrides(cfg, ov), verbose=not a.quiet)
        rows.append(dict(ts=datetime.now().isoformat(timespec="seconds"), source=a.source,
                         overrides=" ".join(a.set + ov), **res))
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out, mode="a", header=not out.exists(), index=False)
    if len(rows) > 1:
        df["overrides"] = df.overrides.replace("", "(base config)")
        print(df.sort_values("score", ascending=False)[["overrides", "score", "u2i_ndcg_at_10", "i2i_ndcg_at_10",
                                                         "u2i_recall_cold_users", "u2i_recall_new_items"]]
              .head(25).to_string(index=False))


if __name__ == "__main__":
    main()
