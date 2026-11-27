"""Check the DB connection and download all train tables into data/cache/ for offline work.

    python -m src.download --check     # only test the connection and permissions
    python -m src.download             # download everything (overwrites the cache)

The cache holds published data only (no credentials). Keep it inside the team.
Data grows every day (new round): run it again before building a new submission.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from .config import load_config
from .data import connect, load_db

CHECKS = [
    ("connection", "SELECT current_user, current_database()"),
    ("current round", "SELECT round_id, as_of, test_from, test_to FROM raw.current_round"),
    ("raw.products", "SELECT count(*) FROM raw.products"),
    ("raw.events", "SELECT count(*), max(event_ts)::date FROM raw.events"),
    ("raw.test_users", "SELECT count(*) FROM raw.test_users"),
    ("raw.test_items", "SELECT count(*), count(*) FILTER (WHERE is_new) FROM raw.test_items"),
    ("event types", "SELECT string_agg(event_type || ':' || n, ', ') FROM "
                    "(SELECT event_type, count(*) n FROM raw.events GROUP BY 1 ORDER BY 2 DESC) t"),
    ("ml.recs_u2i", "SELECT count(*) FROM ml.recs_u2i WHERE false"),
    ("ml.recs_i2i", "SELECT count(*) FROM ml.recs_i2i WHERE false"),
    ("eval.my_quota", "SELECT used_today, daily_quota, left_today FROM eval.my_quota"),
]


def check() -> bool:
    ok = True
    conn = connect()
    try:
        for name, sql in CHECKS:
            try:
                with conn.cursor() as cur:
                    cur.execute(sql)
                    print(f"  OK   {name:18s} {cur.fetchone()}")
            except Exception as e:  # noqa: BLE001
                conn.rollback()
                ok = False
                print(f"  FAIL {name:18s} {str(e).splitlines()[0]}")
    finally:
        conn.close()
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--cache", default="data/cache")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)

    print("Checking connection ...")
    if not check():
        raise SystemExit("connection/permissions problem, see FAIL lines above")
    if a.check:
        return
    cfg = load_config(a.config)
    t0 = time.time()
    print(f"Downloading published data into {a.cache}/ ...")
    d = load_db(cfg, a.cache, force=True, verbose=True)
    size = sum(p.stat().st_size for p in Path(a.cache).glob("*.pkl")) / 2**20
    print(f"done in {time.time() - t0:.0f}s, {size:.0f} MB. Round {d.meta.get('round_id')}, data as_of "
          f"{d.meta['as_of']}, test window {d.meta.get('test_from')}..{d.meta.get('test_to')}")
    print("eval.settings:")
    for k, v in d.meta.get("settings", {}).items():
        print(f"  {k:24s} {v}")


if __name__ == "__main__":
    main()
