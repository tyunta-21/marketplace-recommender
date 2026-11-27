import numpy as np
import pytest

from src.config import apply_overrides, load_config
from src.data import make_synthetic, to_ts
from src.evaluate import offline_eval
from src.models import run_all
from src.recommend import validate

K = 10


@pytest.fixture(scope="module")
def setup():
    cfg = load_config("config.yaml")
    data = make_synthetic(n_products=200, n_users=300, seed=1)
    now = to_ts(data.meta["as_of"], end_of_day=True)
    users = data.test_users.user_id.to_numpy()
    targets = data.test_items.product_id.to_numpy()
    u2i, i2i, ctx = run_all(data, cfg, now, users, targets, K)
    return cfg, data, u2i, i2i, ctx, users, targets


def test_submission_format(setup):
    cfg, data, u2i, i2i, ctx, users, targets = setup
    assert validate(u2i, i2i, users, targets, set(ctx.space.ids[ctx.is_new]), K) == []
    assert list(u2i.columns) == ["user_id", "rank", "product_id", "score"]
    assert list(i2i.columns) == ["product_id", "rank", "similar_id", "score"]


def test_no_seen_items(setup):
    cfg, data, u2i, *_ = setup
    seen = set(zip(data.events.user_id, data.events.product_id))
    assert not any((u, p) in seen for u, p in zip(u2i.user_id, u2i.product_id))


def test_new_items_quota(setup):
    cfg, data, u2i, i2i, ctx, *_ = setup
    new = set(ctx.space.ids[ctx.is_new])
    per_user = u2i.assign(n=u2i.product_id.isin(new)).groupby("user_id").n.sum()
    assert (per_user >= cfg["u2i"]["new_items_quota"]).all()


def test_ranks_sorted_by_score(setup):
    u2i, i2i = setup[2], setup[3]
    for df, key in ((u2i, "user_id"), (i2i, "product_id")):
        s = df.sort_values([key, "rank"])
        assert (s.groupby(key).score.diff().dropna() <= 1e-9).all()


def test_i2i_same_category_dominates(setup):
    cfg, data, u2i, i2i, *_ = setup
    cat = dict(zip(data.products.product_id, data.products.category))
    same = np.mean([cat[a] == cat[b] for a, b in zip(i2i.product_id, i2i.similar_id)])
    assert same > 0.5


def test_k_is_respected(setup):
    cfg, data, *_ = setup
    now = to_ts(data.meta["as_of"], end_of_day=True)
    u2i, i2i, _ = run_all(data, cfg, now, data.test_users.user_id[:20], data.test_items.product_id[:5], 30)
    assert (u2i.groupby("user_id").size() == 30).all() and (i2i.groupby("product_id").size() == 30).all()


def test_offline_beats_popularity_only():
    cfg = load_config("config.yaml")
    data = make_synthetic(seed=3)
    cfg = apply_overrides(cfg, ["u2i.w_coview=0"])
    full = offline_eval(data, cfg, verbose=False)
    pop = offline_eval(data, apply_overrides(cfg, ["u2i.w_content=0"]), verbose=False)
    assert full["u2i_users_covered"] == 1.0
    assert full["u2i_ndcg_at_10"] >= pop["u2i_ndcg_at_10"]


def test_overrides():
    cfg = apply_overrides({"a": {"b": 1, "c": None}}, ["a.b=0.5", "a.c=[1, 2]"])
    assert cfg == {"a": {"b": 0.5, "c": [1, 2]}}
    for bad in ("a.typo=1", "x.y=1"):     # a typo or a setting from newer code must not be ignored silently
        with pytest.raises(KeyError):
            apply_overrides(cfg, [bad])
    assert apply_overrides({"event_weights": {"view": 1}}, ["event_weights.share=2"])["event_weights"]["share"] == 2


def test_error_analysis_tables(setup):
    from src.error_analysis import analyse
    cfg, data, *_ = setup
    details: dict = {}
    res = offline_eval(data, cfg, verbose=False, details=details)
    tables = analyse(details)
    assert set(tables) >= {"u2i_by_history", "i2i_new_vs_old", "i2i_by_category"}
    h = tables["u2i_by_history"]
    assert h.n.sum() == res["n_users"] and abs(h.share.sum() - 1) < 1e-3


def test_seen_and_recent_options(setup):
    from src.config import apply_overrides
    cfg, data, *_ , users, targets = setup
    now = to_ts(data.meta["as_of"], end_of_day=True)
    c = apply_overrides(cfg, ["u2i.exclude_seen=false", "u2i.max_seen=2", "u2i.w_seen=1", "u2i.w_recent=0.3"])
    u2i, _, _ = run_all(data, c, now, users[:50], targets[:5], K)
    seen = set(zip(data.events.user_id, data.events.product_id))
    per_user = u2i.assign(s=[(u, p) in seen for u, p in zip(u2i.user_id, u2i.product_id)]).groupby("user_id").s.sum()
    assert per_user.max() <= 2 and per_user.sum() > 0          # seen items allowed, but capped
    assert u2i.groupby("user_id").size().eq(K).all()


def test_i2i_options_run(setup):
    from src.config import apply_overrides
    cfg, data, *_ , users, targets = setup
    now = to_ts(data.meta["as_of"], end_of_day=True)
    c = apply_overrides(cfg, ["i2i.w_coview_2hop=1", "i2i.coview_2hop_new_only=false", "i2i.coview_alpha=0.7",
                              "i2i.coview_half_life=30", "i2i.w_same_cat=0.3", "i2i.w_price=0.3"])
    _, i2i, _ = run_all(data, c, now, users[:5], targets, K)
    assert i2i.groupby("product_id").size().eq(K).all()
    assert not (i2i.product_id == i2i.similar_id).any()


def test_cold_user_options(setup):
    from src.config import apply_overrides
    cfg, data, *_ , users, targets = setup
    now = to_ts(data.meta["as_of"], end_of_day=True)
    c = apply_overrides(cfg, ["u2i.w_cold_coview=1", "u2i.w_cold_pop=0.3", "u2i.w_cold_trend=0.3",
                              "u2i.w_cold_catpop=0.5", "u2i.cold_threshold=5"])
    u2i, _, _ = run_all(data, c, now, np.append(users[:30], 999999), targets[:3], K)
    assert u2i.groupby("user_id").size().eq(K).all() and u2i.user_id.nunique() == 31
