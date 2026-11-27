"""Chekka holatlar (QA, issue #17): ma'lumotlar "qiyshiq" bo'lsa nima bo'ladi.

src/ dagi kod o'zgarmaydi: testlar faqat model xatti-harakatini tekshiradi.
"""
from dataclasses import replace

import numpy as np
import pandas as pd

from src.config import load_config
from src.data import make_synthetic, to_ts
from src.models import run_all
from src.recommend import validate

K = 10
CFG = load_config("config.yaml")
DATA = make_synthetic(n_products=200, n_users=300, seed=1)   # kichik o'yinchoq ma'lumotlar
NOW = to_ts(DATA.meta["as_of"], end_of_day=True)


def recs(data, users, targets):
    u2i, i2i, _ = run_all(data, CFG, NOW, np.array(users), np.array(targets), K)
    return u2i, i2i


def _warm_users(n=30):
    """Tarixi bor foydalanuvchilar (uchun 'ko'rilganlar chiqmasin' testi mazmunli bo'lsin)."""
    return DATA.events.user_id.drop_duplicates().to_numpy()[:n]


def test_new_user_gets_10_recs():
    """Yangi foydalanuvchi (tarixi yo'q) ham 10 ta tavsiya oladi."""
    u2i, _ = recs(DATA, [999999], DATA.test_items.product_id[:1])
    assert len(u2i) == K and u2i.product_id.nunique() == K


def test_item_with_empty_text_fields_has_10_similar():
    """Sarlavha, brend, rang va materiali bo'sh mahsulot uchun ham 10 ta o'xshash mahsulot topiladi."""
    products = DATA.products.copy()
    products.loc[0, ["title", "brand", "color", "material"]] = ""
    target = products.product_id.iloc[0]
    _, i2i = recs(replace(DATA, products=products), [1], [target])
    got = i2i[i2i.product_id == target]
    assert len(got) == K and got.similar_id.nunique() == K


def test_duplicated_events_give_recs_without_duplicates():
    """Har bir event ikki marta yozilgan bo'lsa ham tavsiyalar bor va takrorlanmaydi."""
    events = pd.concat([DATA.events, DATA.events], ignore_index=True)
    users = _warm_users()
    u2i, _ = recs(replace(DATA, events=events), users, DATA.test_items.product_id[:1])
    per_user = u2i.groupby("user_id").product_id
    assert (per_user.size() == K).all() and (per_user.nunique() == K).all()
    assert set(u2i.user_id) == set(users)


def test_duplicated_product_rows_give_no_repeats_in_similar():
    """Mahsulot qatorlari ikki marta yozilsa, o'xshashlar ro'yxatida takror bo'lmaydi."""
    products = pd.concat([DATA.products, DATA.products.iloc[:40]], ignore_index=True)
    targets = DATA.products.product_id[:20]
    _, i2i = recs(replace(DATA, products=products), [1], targets)
    assert not i2i.duplicated(["product_id", "similar_id"]).any()


def test_nan_price_does_not_crash():
    """Bir nechta mahsulotning narxi NaN bo'lsa, xato chiqmaydi va ro'yxatlar to'liq."""
    products = DATA.products.copy()
    products.loc[:9, "price"] = np.nan
    targets = products.product_id[:5]
    u2i, i2i = recs(replace(DATA, products=products), _warm_users(10), targets)
    assert u2i.groupby("user_id").size().eq(K).all()
    assert i2i.groupby("product_id").size().eq(K).all()


def test_seen_items_not_in_u2i_and_item_not_in_own_i2i():
    """Ko'rilgan mahsulotlar u2i ga tushmaydi; i2i da mahsulotning o'zi yo'q."""
    users = _warm_users()
    targets = DATA.test_items.product_id.to_numpy()
    u2i, i2i = recs(DATA, users, targets)
    seen = set(zip(DATA.events.user_id, DATA.events.product_id))
    assert not any((u, p) in seen for u, p in zip(u2i.user_id, u2i.product_id))
    assert not (i2i.product_id == i2i.similar_id).any()


def test_each_list_has_10_distinct_items_and_ranks_1_to_10():
    """Har bir ro'yxatda aynan 10 ta turli mahsulot bor, rank 1..10 tartibida."""
    u2i, i2i = recs(DATA, _warm_users(), DATA.test_items.product_id)
    for df, key, item in ((u2i, "user_id", "product_id"), (i2i, "product_id", "similar_id")):
        g = df.groupby(key)
        assert (g.size() == K).all() and (g[item].nunique() == K).all()
        assert g["rank"].apply(lambda r: sorted(r) == list(range(1, K + 1))).all()


def test_item_missing_from_catalog_is_silently_skipped():
    """Katalogda yo'q mahsulot (product_id=123) uchun javob jim bo'sh qaytadi (#bug: topshirishda xavfli)."""
    assert 123 not in set(DATA.products.product_id)
    targets = [123, DATA.products.product_id.iloc[0]]
    u2i, i2i = recs(DATA, [1], targets)
    assert 123 not in set(i2i.product_id)                       # xato ham, qator ham yo'q
    problems = validate(u2i, i2i, [1], targets, set(), K)       # lekin validate() buni ushlaydi
    assert any("i2i covers" in p for p in problems)
