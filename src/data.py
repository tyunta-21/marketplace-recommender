"""Loading data from Postgres (or a synthetic generator) into pandas.

Real DB (rounds): the data is published day by day up to raw.data_clock.as_of.
Each round asks for recommendations for raw.test_users (u2i) and raw.test_items (i2i)
and scores them on the next 14 days, which are hidden. We only ever read events <= as_of.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class Data:
    products: pd.DataFrame     # product_id, title, category, brand, price, color, gender, material, available_from, created_at
    events: pd.DataFrame       # session_id, user_id, product_id, event_ts, event_type
    users: pd.DataFrame        # user_id, signup_date, gender, region
    test_users: pd.DataFrame   # user_id
    test_items: pd.DataFrame   # product_id, is_new
    meta: dict = field(default_factory=dict)   # as_of, round_id, test_from, test_to, settings

    @property
    def as_of(self) -> pd.Timestamp:
        return pd.Timestamp(self.meta["as_of"], tz="UTC")

    def until(self, ts_exclusive: pd.Timestamp) -> "Data":
        """Copy with events strictly before ts (used for the offline split)."""
        return replace(self, events=self.events[self.events.event_ts < ts_exclusive])


def to_ts(day, end_of_day: bool = False) -> pd.Timestamp:
    ts = pd.Timestamp(str(day)[:10], tz="UTC")
    return ts + pd.Timedelta(days=1) if end_of_day else ts


# ---------------------------------------------------------------- Postgres
def connect():
    import psycopg2
    from dotenv import load_dotenv

    load_dotenv(Path.cwd() / ".env")
    missing = [k for k in ("PGHOST", "PGDATABASE", "PGUSER", "PGPASSWORD") if not os.getenv(k)]
    if missing:
        raise RuntimeError(f".env is missing {missing}; put .env in the project folder (see .env.example)")
    return psycopg2.connect("", application_name="t7_recsys",
                            options="-c statement_timeout=900000")  # 15 min limit from the TZ


def _read(conn, sql: str, params=None) -> pd.DataFrame:
    with conn.cursor() as cur:
        cur.execute(sql, params)
        cols = [d[0] for d in cur.description]
        return pd.DataFrame(cur.fetchall(), columns=cols)


TABLES = {
    "products": """SELECT product_id, title, category, brand, price::float8 AS price, color, gender, material,
                          available_from, created_at FROM raw.products""",
    "events": """SELECT session_id, user_id, product_id, event_ts, event_type
                   FROM raw.events WHERE event_ts < %(end)s""",
    "users": "SELECT user_id, signup_date, gender, region FROM raw.users",
    "test_users": "SELECT user_id FROM raw.test_users",
    "test_items": "SELECT product_id, is_new FROM raw.test_items",
}


def read_meta(conn) -> dict:
    clock = _read(conn, "SELECT as_of FROM raw.data_clock")
    rnd = _read(conn, "SELECT round_id, as_of, test_from, test_to, n_keys FROM raw.current_round")
    settings = _read(conn, "SELECT key, value FROM eval.settings")
    meta = dict(as_of=str(clock.as_of.max()), settings=dict(zip(settings.key, settings.value)))
    if len(rnd):
        r = rnd.iloc[0]
        meta.update(round_id=int(r.round_id), round_as_of=str(r.as_of), test_from=str(r.test_from),
                    test_to=str(r.test_to), n_keys=int(r.n_keys))
    return meta


def cache_meta(cache_dir) -> dict | None:
    p = Path(cache_dir) / "meta.json"
    return json.loads(p.read_text()) if p.exists() else None


def load_db(cfg: dict, cache_dir: str | None = "data/cache", force: bool = False,
            verbose: bool = False, offline_ok: bool = True) -> Data:
    """Data is downloaded once (python -m src.download) and then always read from the local cache.
    Only `force=True` (src.download) talks to the DB for data; otherwise we just warn when the
    DB has moved to a newer round than the cache."""
    cache = Path(cache_dir) if cache_dir else None
    cm = cache_meta(cache) if cache else None
    if cache and not force and cm and all((cache / f"{k}.pkl").exists() for k in TABLES):
        if verbose:
            print(f"using local cache (as_of={cm['as_of']}, round {cm.get('round_id')}); "
                  f"refresh only when needed: python -m src.download")
        return _load_cache(cache)
    conn = None
    try:
        conn = connect()
        meta = read_meta(conn)
    except Exception as e:  # noqa: BLE001
        if conn is None and cache and cache_meta(cache) and offline_ok:
            if verbose:
                print(f"no DB connection ({str(e).splitlines()[0]}); using cache as_of={cache_meta(cache)['as_of']}")
            return _load_cache(cache)
        raise
    try:
        end = to_ts(meta["as_of"], end_of_day=True)
        frames = {}
        for name, sql in TABLES.items():
            if verbose:
                print(f"  {name:11s} ...", end=" ", flush=True)
            frames[name] = _read(conn, sql, dict(end=end))
            if verbose:
                print(f"{len(frames[name]):>9,} rows")
    finally:
        conn.close()
    d = _clean(Data(**frames, meta=meta))
    if cache:
        cache.mkdir(parents=True, exist_ok=True)
        for k in TABLES:
            getattr(d, k).to_pickle(cache / f"{k}.pkl")
        (cache / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    return d


def _load_cache(cache: Path) -> Data:
    return Data(**{k: pd.read_pickle(cache / f"{k}.pkl") for k in TABLES}, meta=cache_meta(cache))


def _clean(d: Data) -> Data:
    p = d.products.copy()
    for c in ("created_at", "available_from"):
        p[c] = pd.to_datetime(p[c], utc=True)
    for c in ("title", "category", "brand", "color", "gender", "material"):
        p[c] = p[c].fillna("").astype(str)
    d.products = p.reset_index(drop=True)
    d.events["event_ts"] = pd.to_datetime(d.events["event_ts"], utc=True)
    d.test_items["is_new"] = d.test_items["is_new"].fillna(False).astype(bool)
    return d


def k_from(data: Data, cfg: dict) -> int:
    """List length: eval.settings if it has one, else config."""
    s = (data.meta or {}).get("settings", {})
    for key in ("k", "top_k", "topk", "k_u2i", "n_recs"):
        if str(s.get(key, "")).strip().isdigit():
            return int(s[key])
    return int(cfg.get("k", 10))


# ---------------------------------------------------------------- synthetic
_CATS = {"smartfon": ["ekran", "kamera"], "quloqchin": ["simsiz", "ovoz"], "choyshab": ["paxta", "yumshoq"],
         "idish": ["oshxona", "chinni"], "krossovka": ["sport", "yengil"], "kurtka": ["qishki", "issiq"],
         "soat": ["aqlli", "charm"], "sumka": ["ayollar", "katta"]}
_ADJ = ["yengil", "qulay", "premium", "arzon", "zamonaviy", "klassik"]
_COLORS = ["qora", "oq", "ko'k", "qizil", "yashil", "pushti", "jigarrang"]
_MATERIALS = ["paxta", "teri", "plastik", "metall", "sintetik"]
_GENDERS = ["erkak", "ayol", "uniseks"]


def make_synthetic(n_products: int = 400, n_users: int = 600, seed: int = 0,
                   as_of: str = "2026-11-01", n_new: int = 40) -> Data:
    """Small fake dataset with the real schema and some structure (users prefer categories/brands)."""
    rng = np.random.default_rng(seed)
    end = to_ts(as_of, end_of_day=True)
    cats = list(_CATS)
    brands = [f"Brand{i:02d}" for i in range(1, 16)]
    rows = []
    for pid in range(200001, 200001 + n_products):
        c = str(rng.choice(cats)); b = str(rng.choice(brands)); col = str(rng.choice(_COLORS))
        is_new = pid >= 200001 + n_products - n_new
        created = end - pd.Timedelta(days=int(rng.integers(1, 4)) if is_new else int(rng.integers(30, 400)))
        rows.append(dict(product_id=pid, title=f"{rng.choice(_ADJ)} {c} {b} {col}", category=c, brand=b,
                         price=float(round(rng.lognormal(12.5, 0.8), -3)), color=col,
                         gender=str(rng.choice(_GENDERS)), material=str(rng.choice(_MATERIALS)),
                         available_from=created + pd.Timedelta(days=14), created_at=created))
    products = pd.DataFrame(rows)
    old = products[products.created_at < end - pd.Timedelta(days=5)].reset_index(drop=True)

    users = pd.DataFrame(dict(user_id=np.arange(1, n_users + 1),
                              signup_date=[end - pd.Timedelta(days=int(x)) for x in rng.integers(10, 500, n_users)],
                              gender=rng.choice(["erkak", "ayol", None], n_users),
                              region=rng.choice(["Toshkent sh.", "Samarqand", "Buxoro"], n_users)))
    fav_c = {u: rng.choice(cats, 2, replace=False) for u in users.user_id}
    fav_b = {u: rng.choice(brands, 3, replace=False) for u in users.user_id}
    pop = rng.zipf(1.6, len(old)).astype(float)
    ev, sid = [], 2312000000
    types = np.array(["view", "wishlist", "cart", "purchase"])
    start = end - pd.Timedelta(days=120)
    span = (end - start).total_seconds()
    for u in users.user_id:
        n_sess = int(rng.integers(0, 12)) if u % 7 else int(rng.integers(0, 2))  # every 7th user is cold
        for _ in range(n_sess):
            sid += 1
            t0 = start + pd.Timedelta(seconds=float(rng.uniform(0, span - 7200)))
            c = rng.choice(fav_c[u]) if rng.random() < 0.8 else rng.choice(cats)
            cand = old[old.category == c]
            p = pop[cand.index] * np.where(cand.brand.isin(fav_b[u]), 4.0, 1.0)
            items = rng.choice(cand.product_id.values, size=min(len(cand), int(rng.integers(1, 6))),
                               replace=False, p=p / p.sum())
            for k, it in enumerate(items):
                ev.append((sid, int(u), int(it), t0 + pd.Timedelta(minutes=k), str(types[min(3, rng.geometric(0.7) - 1)])))
    events = pd.DataFrame(ev, columns=["session_id", "user_id", "product_id", "event_ts", "event_type"])
    test_users = users[["user_id"]].sample(frac=0.8, random_state=seed).reset_index(drop=True)
    ti = products.sample(min(150, len(products)), random_state=seed)[["product_id"]].reset_index(drop=True)
    new_ids = set(products.product_id[products.created_at >= end - pd.Timedelta(days=5)])
    ti["is_new"] = ti.product_id.isin(new_ids)
    meta = dict(as_of=as_of, round_id=0, test_from=str((end).date()), test_to=str((end + pd.Timedelta(days=13)).date()),
                settings={})
    return Data(products, events, users, test_users, ti, meta)
