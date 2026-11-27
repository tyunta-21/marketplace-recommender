"""u2i and i2i recommenders built on the content item space."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .data import Data
from .profiles import impute_new_items_pop, interaction_matrix, popularity, seen_matrix
from .vectors import ItemSpace, build_item_space


@dataclass
class Context:
    space: ItemSpace
    sim: np.ndarray          # item x item content cosine
    pop: np.ndarray          # popularity incl. imputed for new items
    is_new: np.ndarray       # no history in train (or flagged new in test_items)
    allowed: np.ndarray      # item can be recommended (available before the test window ends)
    now: pd.Timestamp
    k: int
    categories: np.ndarray = None   # category per item row
    prices: np.ndarray = None       # price per item row (NaN if unknown)


def build_context(data: Data, cfg: dict, now: pd.Timestamp, k: int = 10,
                  catalog_until: pd.Timestamp | None = None) -> Context:
    """now: events before it are history. catalog_until: products created before it are in the
    catalog (offline: products published during the test window are 'new items' without history,
    like raw.test_items.is_new in a real round). Test items are always kept."""
    cat_end = catalog_until if catalog_until is not None else now
    keep = (data.products.created_at < cat_end) | data.products.product_id.isin(data.test_items.product_id)
    products = data.products[keep].reset_index(drop=True)
    space = build_item_space(products, cfg)
    sim = space.similarity()
    has_hist = np.zeros(len(space.ids), bool)
    has_hist[[space.index[p] for p in data.events.product_id.unique() if p in space.index]] = True
    flagged = set(data.test_items.product_id[data.test_items.is_new]) if len(data.test_items) else set()
    is_new = ~has_hist | np.isin(space.ids, list(flagged))
    pop = popularity(data.events, space, cfg, now)
    pop = impute_new_items_pop(pop, ~is_new, products.category.to_numpy(), cfg["u2i"]["new_item_pop_factor"])
    horizon = now + pd.Timedelta(days=cfg.get("test_days", 14))
    allowed = (products.available_from.isna() | (products.available_from < horizon)).to_numpy()
    return Context(space, sim, pop, is_new, allowed, now, k, products.category.to_numpy(),
                   pd.to_numeric(products.price, errors="coerce").to_numpy(float))


def _topk(scores: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Row-wise top-k indices sorted by score desc (ties -> lower index)."""
    k = min(k, scores.shape[1])
    part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    part_scores = np.take_along_axis(scores, part, 1)
    order = np.lexsort((part, -part_scores), axis=1)
    idx = np.take_along_axis(part, order, 1)
    return idx, np.take_along_axis(scores, idx, 1)


def _to_frame(keys: np.ndarray, idx: np.ndarray, sc: np.ndarray, space: ItemSpace,
              key_col: str, item_col: str) -> pd.DataFrame:
    n, k = idx.shape
    df = pd.DataFrame({key_col: np.repeat(keys, k), "rank": np.tile(np.arange(1, k + 1), n),
                       item_col: space.ids[idx.ravel()], "score": sc.ravel().astype(float)})
    return df[np.isfinite(df.score)].reset_index(drop=True)


# ----------------------------------------------------------------------- i2i
def coview_rows(events: pd.DataFrame, space: ItemSpace, rows: np.ndarray, now: pd.Timestamp,
                days: int, alpha: float = 0.5, half_life: float | None = None) -> np.ndarray:
    """Normalized co-session counts for the given item rows (train only).
    alpha=0.5: cosine; alpha>0.5 divides more by the target's own popularity, alpha<0.5 punishes
    popular candidates more. half_life (days): recent sessions count more."""
    e = events[(events.event_ts >= now - pd.Timedelta(days=days)) & events.product_id.isin(space.index.keys())]
    e = e.drop_duplicates(["session_id", "product_id"])
    if not len(e):
        return np.zeros((len(rows), len(space.ids)), np.float32)
    s_codes, _ = pd.factorize(e.session_id)
    w = np.ones(len(e), np.float32)
    if half_life:
        last = e.groupby("session_id").event_ts.transform("max")
        w = np.power(0.5, (now - last).dt.total_seconds().to_numpy() / 86400.0 / half_life).astype(np.float32)
    b = sp.csr_matrix((w, (s_codes, e.product_id.map(space.index))),
                      shape=(s_codes.max() + 1, len(space.ids)))
    bin_ = b.copy(); bin_.data[:] = 1.0
    c = (bin_.T.tocsr()[rows] @ b).toarray()     # weighted by the session weight once
    deg = np.asarray(b.sum(0)).ravel()
    c /= np.power(deg[rows], alpha)[:, None] * np.power(deg, 1.0 - alpha)[None, :] + 1e-9
    return c.astype(np.float32)


def _coview_2hop(data: Data, ctx: Context, c: dict, rows: np.ndarray, has_cv: np.ndarray) -> np.ndarray:
    """Co-view borrowed from the target's nearest content neighbours that have co-view history:
    sum_j sim(t, j) * coview(j, .) / sum_j sim(t, j). Helps new items, which have no sessions yet."""
    n = int(c.get("n_neighbors", 10))
    s = ctx.sim[rows].copy()
    s[:, ~has_cv] = -np.inf
    s[np.arange(len(rows)), rows] = -np.inf
    nb = np.argpartition(-s, n - 1, axis=1)[:, :n]
    w = np.maximum(np.take_along_axis(s, nb, 1), 0.0)
    uniq, inv = np.unique(nb, return_inverse=True)
    cv = coview_rows(data.events, ctx.space, uniq, ctx.now, c["coview_days"],
                     c.get("coview_alpha", 0.5), c.get("coview_half_life"))
    out = np.einsum("tn,tnm->tm", w, cv[inv.reshape(nb.shape)])
    return out / np.maximum(w.sum(1, keepdims=True), 1e-9)


def recommend_i2i(data: Data, ctx: Context, cfg: dict, target_ids: np.ndarray) -> pd.DataFrame:
    c = cfg["i2i"]
    target_ids = np.asarray([t for t in target_ids if t in ctx.space.index])
    rows = np.array([ctx.space.index[t] for t in target_ids], dtype=int)
    scores = c["w_content"] * ctx.sim[rows]
    if c.get("w_coview", 0) > 0:
        scores = scores + c["w_coview"] * coview_rows(data.events, ctx.space, rows, ctx.now, c["coview_days"],
                                                      c.get("coview_alpha", 0.5), c.get("coview_half_life"))
    if c.get("w_coview_2hop", 0) > 0:
        recent = data.events[data.events.event_ts >= ctx.now - pd.Timedelta(days=c["coview_days"])]
        has_cv = np.zeros(len(ctx.space.ids), bool)
        has_cv[[ctx.space.index[p] for p in recent.product_id.unique() if p in ctx.space.index]] = True
        sel = np.flatnonzero(ctx.is_new[rows] if c.get("coview_2hop_new_only", True) else np.ones(len(rows), bool))
        for s in range(0, len(sel), 500):          # batches keep memory small
            b = sel[s:s + 500]
            scores[b] = scores[b] + c["w_coview_2hop"] * _coview_2hop(data, ctx, c, rows[b], has_cv)
    if c.get("w_same_cat", 0) > 0 and ctx.categories is not None:
        scores = scores + c["w_same_cat"] * (ctx.categories[rows][:, None] == ctx.categories[None, :])
    if c.get("w_price", 0) > 0 and ctx.prices is not None and np.isfinite(ctx.prices).any():
        lp = np.log1p(np.nan_to_num(ctx.prices, nan=float(np.nanmedian(ctx.prices))))
        scores = scores + c["w_price"] * np.exp(-np.abs(lp[rows][:, None] - lp[None, :]) / c.get("price_scale", 0.5))
    if c.get("w_pop", 0) > 0:
        scores = scores + c["w_pop"] * ctx.pop[None, :]
    new_t = ctx.is_new[rows]
    if c.get("w_pop_new", 0) > 0 and new_t.any():   # new targets have no co-view: lean on popular similar items
        scores[new_t] = scores[new_t] + c["w_pop_new"] * ctx.pop[None, :]
    scores = scores.astype(np.float32)
    scores[:, ~ctx.allowed] = -np.inf
    # duplicated product rows: keep only the row the id maps to, so a product never repeats in the list
    canon = np.fromiter((ctx.space.index[p] == i for i, p in enumerate(ctx.space.ids)), bool, len(ctx.space.ids))
    scores[:, ~canon] = -np.inf
    scores[np.arange(len(rows)), rows] = -np.inf   # never recommend the item itself
    idx, sc = _topk(scores, ctx.k)
    return _to_frame(target_ids, idx, sc, ctx.space, "product_id", "similar_id")


# ----------------------------------------------------------------------- u2i
def recommend_u2i(data: Data, ctx: Context, cfg: dict, user_ids: np.ndarray,
                  batch: int = 2000) -> pd.DataFrame:
    c = cfg["u2i"]
    user_ids = np.asarray(user_ids)
    uidx = {u: i for i, u in enumerate(user_ids)}
    W = interaction_matrix(data.events, uidx, ctx.space, cfg, ctx.now)
    seen = seen_matrix(data.events, uidx, ctx.space)
    demo = _demo_pop(data, ctx, cfg, user_ids) if c.get("w_demo_pop", 0) > 0 and len(data.users) else None
    # user's category shares (from the weighted history) x item popularity: "popular in my categories"
    cat_codes, _ = pd.factorize(ctx.categories)
    item_cat = sp.csr_matrix((np.ones(len(cat_codes)), (np.arange(len(cat_codes)), cat_codes)))
    R = _last_session_matrix(data.events, uidx, ctx.space, cfg) if c.get("w_recent", 0) > 0 else None
    # cold users: few events -> the content profile is weak; optional extra signals only for them
    n_ev = data.events[data.events.user_id.isin(uidx.keys())].groupby("user_id").size()
    cold = pd.Series(user_ids).map(n_ev).fillna(0).to_numpy() <= c.get("cold_threshold", 3)
    w_cc, w_cp, w_ct, w_ccat = (c.get(k, 0.0) for k in ("w_cold_coview", "w_cold_pop", "w_cold_trend", "w_cold_catpop"))
    trend = popularity(data.events, ctx.space, cfg, ctx.now, days=c.get("trend_days", 7)) if w_ct > 0 else None
    cv = None
    if c.get("w_coview", 0) > 0 or (w_cc > 0 and cold.any()):
        cv = coview_rows(data.events, ctx.space, np.arange(len(ctx.space.ids)), ctx.now, c.get("coview_days", 120))
        np.fill_diagonal(cv, 0.0)

    out_idx, out_sc = [], []
    for s in range(0, len(user_ids), batch):
        sl = slice(s, s + batch)
        Wb = W[sl]
        score = c["w_content"] * _profile_scores(Wb, ctx.sim) + c["w_pop"] * ctx.pop[None, :]
        if R is not None:    # short-term intent: items like the ones in the user's last session
            score = score + c["w_recent"] * _profile_scores(R[sl], ctx.sim)
        if cv is not None and c.get("w_coview", 0) > 0:   # bonus hybrid: items co-viewed with the user's items
            cf = np.asarray(Wb @ cv)
            cf /= np.maximum(cf.max(1, keepdims=True), 1e-9)
            score = score + c["w_coview"] * cf
        if c.get("w_catpop", 0) > 0:
            share = np.asarray((Wb @ item_cat).todense())
            share /= np.maximum(share.sum(1, keepdims=True), 1e-12)
            score = score + c["w_catpop"] * (share @ item_cat.T.toarray()) * ctx.pop[None, :]
        cb = cold[sl]
        if cb.any() and (w_cc or w_cp or w_ct or w_ccat):
            extra = np.zeros((cb.sum(), score.shape[1]), np.float32)
            Wc = Wb[np.flatnonzero(cb)]
            if w_cc > 0:
                cf = np.asarray(Wc @ cv)
                extra += w_cc * cf / np.maximum(cf.max(1, keepdims=True), 1e-9)
            if w_cp > 0:
                extra += w_cp * ctx.pop[None, :]
            if w_ct > 0:
                extra += w_ct * trend[None, :]
            if w_ccat > 0:
                share = np.asarray((Wc @ item_cat).todense())
                share /= np.maximum(share.sum(1, keepdims=True), 1e-12)
                extra += w_ccat * (share @ item_cat.T.toarray()) * ctx.pop[None, :]
            score[cb] = score[cb] + extra
        if demo is not None:
            seg_m, seg_rows = demo
            r = seg_rows[sl]
            d = np.zeros_like(score)
            d[r >= 0] = seg_m[r[r >= 0]]
            score = score + c["w_demo_pop"] * d
        score = score.astype(np.float32)
        score[:, ~ctx.allowed] = -np.inf
        if c["exclude_seen"]:
            sb = seen[sl].tocoo()
            score[sb.row, sb.col] = -np.inf
        elif c.get("w_seen", 0) > 0 or c.get("max_seen") is not None:
            score = _seen_items(score, Wb, seen[sl], c.get("w_seen", 0.0), c.get("max_seen"))
        idx, sc = _topk(score, ctx.k)
        q = c.get("new_items_quota", 0)
        if q and (ctx.is_new & ctx.allowed).any():
            idx, sc = _apply_new_quota(score, idx, sc, ctx.is_new, q)
        out_idx.append(idx); out_sc.append(sc)
    return _to_frame(user_ids, np.vstack(out_idx), np.vstack(out_sc), ctx.space, "user_id", "product_id")


def _profile_scores(Wb: sp.csr_matrix, sim: np.ndarray) -> np.ndarray:
    """Cosine between each user's weighted item profile and every item (0 for empty profiles)."""
    ws = np.asarray(Wb @ sim)
    norm = np.sqrt(np.maximum(np.asarray(Wb.multiply(ws).sum(1)).ravel(), 1e-12))
    out = ws / norm[:, None]
    out[np.asarray(Wb.sum(1)).ravel() == 0] = 0.0
    return out


def _last_session_matrix(events: pd.DataFrame, uidx: dict, space: ItemSpace, cfg: dict) -> sp.csr_matrix:
    """users x items: event weights of each user's most recent session(s) only, no time decay."""
    n = int(cfg["u2i"].get("recent_sessions", 1))
    e = events[events.user_id.isin(uidx.keys()) & events.product_id.isin(space.index.keys())]
    last = e.groupby(["user_id", "session_id"]).event_ts.max().reset_index()
    last = last.sort_values("event_ts").groupby("user_id").tail(n)
    e = e.merge(last[["user_id", "session_id"]], on=["user_id", "session_id"])
    w = e.event_type.map(cfg["event_weights"]).fillna(1.0).to_numpy(float)
    return sp.csr_matrix((w, (e.user_id.map(uidx), e.product_id.map(space.index))),
                         shape=(len(uidx), len(space.ids)))


def _seen_items(score: np.ndarray, Wb: sp.csr_matrix, seen_b: sp.csr_matrix, w_seen: float,
                max_seen: int | None) -> np.ndarray:
    """exclude_seen=false: give already seen items a repeat bonus (recency-weighted interaction,
    scaled to [0,1] per user) and keep at most `max_seen` of them per user."""
    score = score.copy()
    if w_seen > 0:
        rep = Wb.toarray()
        rep /= np.maximum(rep.max(1, keepdims=True), 1e-12)
        score += w_seen * rep
    if max_seen is not None:
        sb = seen_b.tocoo()
        if max_seen <= 0:
            score[sb.row, sb.col] = -np.inf
        else:
            masked = np.full_like(score, -np.inf)
            masked[sb.row, sb.col] = score[sb.row, sb.col]
            top_seen = np.argsort(-masked, axis=1)[:, :max_seen]
            keep = np.zeros_like(score, bool)
            np.put_along_axis(keep, top_seen, True, 1)
            drop = np.zeros_like(score, bool)
            drop[sb.row, sb.col] = True
            score[drop & ~keep] = -np.inf
    return score


def _apply_new_quota(score, idx, sc, is_new, q):
    """Guarantee at least q new items per list: replace the weakest old items."""
    new_cols = np.flatnonzero(is_new)
    best_new = new_cols[np.argsort(-score[:, new_cols], axis=1)[:, :q]]
    idx, sc = idx.copy(), sc.copy()
    for r in range(idx.shape[0]):
        need = q - is_new[idx[r]].sum()
        if need <= 0:
            continue
        present = set(idx[r])
        cand = [j for j in best_new[r] if j not in present and np.isfinite(score[r, j])][:need]
        old_pos = [p for p in range(idx.shape[1] - 1, -1, -1) if not is_new[idx[r, p]]][:len(cand)]
        for p, j in zip(old_pos, cand):
            idx[r, p] = j
            sc[r, p] = score[r, j]
        o = np.argsort(-sc[r], kind="stable")
        idx[r], sc[r] = idx[r, o], sc[r, o]
    return idx, sc


def _demo_pop(data: Data, ctx: Context, cfg: dict, user_ids: np.ndarray):
    """Popularity inside user segments (columns from config, e.g. gender, region).
    Returns (segments x items in [0,1], segment row per user or -1)."""
    cols = cfg["u2i"].get("demo_columns", ["gender"])
    u = data.users.set_index("user_id")
    seg = u[cols].astype(object).where(u[cols].notna(), "na").astype(str).apply(lambda r: "|".join(r), axis=1)
    e = data.events[data.events.event_ts >= ctx.now - pd.Timedelta(days=cfg["u2i"]["pop_days"] * 3)]
    e = e[e.product_id.isin(ctx.space.index.keys())]
    e = e.assign(seg=e.user_id.map(seg)).dropna(subset=["seg"])
    codes, uniq = pd.factorize(e.seg)
    w = e.event_type.map(cfg["event_weights"]).fillna(1).to_numpy(float)
    m = sp.csr_matrix((w, (codes, e.product_id.map(ctx.space.index))),
                      shape=(len(uniq), len(ctx.space.ids))).toarray()
    m = np.log1p(m)
    m /= np.maximum(m.max(1, keepdims=True), 1e-9)
    seg_index = {s: i for i, s in enumerate(uniq)}
    rows = pd.Series(user_ids).map(seg).map(seg_index).fillna(-1).astype(int).to_numpy()
    return m.astype(np.float32), rows


def run_all(data: Data, cfg: dict, now: pd.Timestamp, user_ids, target_ids,
            k: int = 10, catalog_until: pd.Timestamp | None = None) -> tuple[pd.DataFrame, pd.DataFrame, Context]:
    ctx = build_context(data, cfg, now, k, catalog_until)
    u2i = recommend_u2i(data, ctx, cfg, np.asarray(user_ids))
    i2i = recommend_i2i(data, ctx, cfg, np.asarray(target_ids))
    return u2i, i2i, ctx
