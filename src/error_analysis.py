"""Error analysis on the offline validation: where is the model weaker?

    python -m src.error_analysis                     # local data cache (data/cache), config.yaml
    python -m src.error_analysis --source synthetic  # no DB needed (for practice)

Writes small aggregated CSV tables to reports/error_analysis/ (no passwords, no raw events):
    u2i_by_history.csv   NDCG/recall of u2i by how many events the user had before the test window
    u2i_by_category.csv  u2i by the user's main category
    i2i_new_vs_old.csv   i2i for new items (no history) vs old items
    i2i_by_category.csv  i2i by the target item's category
    i2i_worst.csv        10 popular targets where i2i found nothing (titles: target, our top-3, true top-3)
Does not change the model and does not use eval.score_run.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .config import load_config
from .data import load_db, make_synthetic
from .evaluate import dcg, offline_eval

HISTORY_BINS = [-1, 0, 3, 10, 50, np.inf]
HISTORY_LABELS = ["0 (yangi)", "1-3", "4-10", "11-50", "51+"]


def per_key(recs: dict, rel: dict, k: int, graded: bool) -> pd.DataFrame:
    rows = []
    for key, items in rel.items():
        g = {i: (2.0 ** w - 1) if graded else 1.0 for i, w in items.items()}
        top = list(recs.get(key, []))[:k]
        ideal = dcg(sorted(g.values(), reverse=True)[:k])
        rows.append(dict(key=key, ndcg=dcg([g.get(i, 0.0) for i in top]) / ideal if ideal > 0 else 0.0,
                         recall=sum(i in g for i in top) / len(g), n_true=len(g)))
    return pd.DataFrame(rows)


def summary(df: pd.DataFrame, by: str) -> pd.DataFrame:
    out = (df.groupby(by, observed=True)
             .agg(n=("key", "size"), ndcg=("ndcg", "mean"), recall=("recall", "mean"),
                  zero_hit_share=("recall", lambda r: float((r == 0).mean())))
             .reset_index())
    out["share"] = out.n / out.n.sum()
    return out.round(4)


def analyse(details: dict) -> dict[str, pd.DataFrame]:
    k, prod = details["k"], details["products"].set_index("product_id")
    ev = details["train"].events
    cat = prod["category"]

    u = per_key(details["ru"], details["rel_u"], k, graded=True)
    n_hist = ev.groupby("user_id").size()
    u["history"] = pd.cut(u.key.map(n_hist).fillna(0), HISTORY_BINS, labels=HISTORY_LABELS)
    main_cat = ev.assign(c=ev.product_id.map(cat)).groupby("user_id")["c"].agg(lambda s: s.mode().iat[0] if len(s.mode()) else "")
    u["main_category"] = u.key.map(main_cat).fillna("(tarix yo'q)").replace("", "(noma'lum)")

    i = per_key(details["ri"], details["rel_i"], k, graded=False)
    i["item_type"] = np.where(i.key.isin(details["new_targets"]), "yangi", "eski")
    i["category"] = i.key.map(cat).fillna("(noma'lum)")

    title = prod["title"]
    worst = i[i.recall == 0].sort_values("n_true", ascending=False).head(10)
    worst_rows = [dict(target=title.get(t, t), category=cat.get(t, ""), type=tp,
                       our_top3=" | ".join(str(title.get(x, x)) for x in details["ri"].get(t, [])[:3]),
                       true_top3=" | ".join(str(title.get(x, x)) for x in list(details["rel_i"][t])[:3]))
                  for t, tp in zip(worst.key, worst.item_type)]
    return {
        "u2i_by_history": summary(u, "history"),
        "u2i_by_category": summary(u, "main_category").sort_values("n", ascending=False),
        "i2i_new_vs_old": summary(i, "item_type"),
        "i2i_by_category": summary(i, "category").sort_values("n", ascending=False),
        "i2i_worst": pd.DataFrame(worst_rows),
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--source", choices=["db", "synthetic"], default="db")
    ap.add_argument("--out", default="reports/error_analysis")
    a = ap.parse_args(argv)
    cfg = load_config(a.config, [])
    data = make_synthetic() if a.source == "synthetic" else load_db(cfg, verbose=True)
    details: dict = {}
    res = offline_eval(data, cfg, verbose=False, details=details)
    print(f"offline score {res['score']:.4f}  u2i {res['u2i_ndcg_at_10']:.4f}  i2i {res['i2i_ndcg_at_10']:.4f}")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for name, df in analyse(details).items():
        df.to_csv(out / f"{name}.csv", index=False)
        print(f"\n== {name}\n{df.to_string(index=False)}")
    print(f"\nsaved to {out}/")


if __name__ == "__main__":
    main()
