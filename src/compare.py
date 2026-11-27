"""Week 2/4 report helpers: compare vectorization methods offline and print i2i samples.

    python -m src.compare                 # table -> reports/vector_comparison.md
    python -m src.compare --emb           # also the sentence-embedding variant
    python -m src.compare --samples 5     # 5 i2i examples with titles -> reports/i2i_samples.md
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .config import apply_overrides, load_config
from .data import k_from, load_db, make_synthetic, to_ts
from .evaluate import offline_eval
from .models import build_context, recommend_i2i

# content-only rows switch off co-view and popularity add-ons, so only the item vectors differ
PURE = ["i2i.w_coview=0", "i2i.w_pop=0", "i2i.w_pop_new=0", "u2i.w_coview=0"]
VARIANTS = {
    "TF-IDF words": PURE + ["text.w_char=0", "item_vector.w_struct=0"],
    "BM25 words": PURE + ["text.word_weighting=bm25", "text.w_char=0", "item_vector.w_struct=0"],
    "TF-IDF char n-gram": PURE + ["text.w_word=0", "item_vector.w_struct=0"],
    "TF-IDF words + char": PURE + ["item_vector.w_struct=0"],
    "Structural only": PURE + ["item_vector.w_text=0"],
    "Mixed text + struct": PURE,
    "Final config (+ co-view, popularity)": [],
}
EMB = {"Mixed + sentence embedding": PURE + ["item_vector.w_emb=0.3"],
       "Sentence embedding only": PURE + ["item_vector.w_emb=1", "item_vector.w_text=0", "item_vector.w_struct=0"]}


def compare(data, cfg, variants) -> pd.DataFrame:
    rows = []
    for name, ov in variants.items():
        print("==", name)
        r = offline_eval(data, apply_overrides(cfg, ov), verbose=False)
        rows.append(dict(variant=name, score=r["score"], i2i_ndcg=r["i2i_ndcg_at_10"],
                         u2i_ndcg=r["u2i_ndcg_at_10"], u2i_recall_cold=r["u2i_recall_cold_users"],
                         recall_new_items=r["u2i_recall_new_items"],
                         overrides=" ".join(o for o in ov if o not in PURE) or "-"))
    return pd.DataFrame(rows)


def samples(data, cfg, n: int, seed: int = 0) -> str:
    now = to_ts(data.meta["as_of"], end_of_day=True)
    ctx = build_context(data, cfg, now, k_from(data, cfg))
    rng = np.random.default_rng(seed)
    pool = [t for t in data.test_items.product_id if t in ctx.space.index]
    targets = rng.choice(pool, min(n, len(pool)), replace=False)
    i2i = recommend_i2i(data, ctx, cfg, targets)
    p = data.products.set_index("product_id")
    out = []
    for t in targets:
        out.append(f"### {p.title[t]}  \n`{t}` · {p.category[t]} · {p.brand[t]} · {p.color[t]} · "
                   f"{p.gender[t]} · {p.material[t]} · {p.price[t]:,.0f} so'm\n")
        out.append("| # | O'xshash mahsulot | Kategoriya | Brend | Rang | Narx | score |\n|---|---|---|---|---|---|---|")
        for r in i2i[i2i.product_id == t].itertuples():
            s = r.similar_id
            out.append(f"| {r.rank} | {p.title[s]} | {p.category[s]} | {p.brand[s]} | {p.color[s]} | "
                       f"{p.price[s]:,.0f} | {r.score:.3f} |")
        out.append("")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--source", choices=["db", "synthetic"], default="db")
    ap.add_argument("--emb", action="store_true")
    ap.add_argument("--samples", type=int, default=0)
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    data = make_synthetic() if a.source == "synthetic" else load_db(cfg, verbose=True)
    Path("reports").mkdir(exist_ok=True)
    if a.samples:
        md = samples(data, cfg, a.samples)
        Path("reports/i2i_samples.md").write_text(md, encoding="utf-8")
        print(md)
        return
    df = compare(data, cfg, {**VARIANTS, **(EMB if a.emb else {})})
    md = df.to_markdown(index=False, floatfmt=".4f") if _has_tabulate() else df.to_string(index=False)
    Path("reports/vector_comparison.md").write_text(md + "\n", encoding="utf-8")
    print(md)


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


if __name__ == "__main__":
    main()
