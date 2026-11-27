"""Build recommendations for the current round and write both tables under one run_id.

    python -m src.recommend --run-name content_v1 --dry-run     # build and check, no DB writes
    python -m src.recommend --run-name content_v1               # write ml.recs_u2i + ml.recs_i2i
    python -m src.recommend --run-name content_v1 --score       # also eval.score_run (10 a day!)
    python -m src.recommend --run-name demo --source synthetic --dry-run

Build at home, send later:
    python -m src.recommend --run-name v2 --dry-run --save-csv out/v2
    python -m src.recommend --run-name v2 --from-csv out/v2 --score
Rounds move on: a CSV is only valid for the round it was built for.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import pandas as pd

from .config import load_config
from .data import k_from, load_db, make_synthetic, to_ts
from .models import run_all


def validate(u2i: pd.DataFrame, i2i: pd.DataFrame, users, targets, new_items: set, k: int) -> list[str]:
    """Checks that the submission matches the task format. Returns a list of problems."""
    errs = []
    cnt = u2i.groupby("user_id").size()
    if set(cnt.index) != set(users):
        errs.append(f"u2i covers {len(cnt)} of {len(set(users))} test users")
    if (cnt != k).any():
        errs.append(f"{int((cnt != k).sum())} users have != {k} items")
    if u2i.duplicated(["user_id", "product_id"]).any():
        errs.append("duplicate items inside a user list")
    ci = i2i.groupby("product_id").size()
    missing = set(targets) - set(ci.index)
    if missing:
        errs.append(f"i2i covers {len(ci)} of {len(set(targets))} test items (missing e.g. {sorted(missing)[:5]})")
    if (ci != k).any():
        errs.append(f"{int((ci != k).sum())} test items have != {k} similar items")
    if (i2i.product_id == i2i.similar_id).any():
        errs.append("i2i contains the item itself")
    if not u2i.product_id.isin(new_items).any():
        errs.append("no new items in u2i (recall on new items will be 0)")
    return errs


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              timeout=5).stdout.strip() or "nogit"
    except Exception:  # noqa: BLE001
        return "nogit"


def write_run(cfg: dict, run_name: str, u2i: pd.DataFrame, i2i: pd.DataFrame, meta: dict,
              params: dict, score: bool) -> int:
    from psycopg2.extras import Json, execute_values

    from .data import connect

    conn = connect()
    try:
        with conn, conn.cursor() as cur:   # one transaction: either everything or nothing
            cur.execute("SELECT round_id FROM raw.current_round")
            now_round = cur.fetchone()[0]
            if meta.get("round_id") is not None and now_round != meta["round_id"]:
                raise SystemExit(f"recommendations were built for round {meta['round_id']}, but the current "
                                 f"round is {now_round}: rebuild them (python -m src.recommend ...)")
            cur.execute("""INSERT INTO ml.model_runs(student_name, model_name, model_version, params, feature_list,
                                                     train_from, train_to, git_commit)
                           VALUES (%s, %s, %s, %s, %s, %s, %s, %s) RETURNING run_id, round_id""",
                        (str(cfg["team_name"]), run_name, str(cfg.get("model_version", "v1")), Json(params),
                         ["category", "brand", "color", "gender", "material", "price_band", "title_tokens"],
                         meta.get("train_from"), meta["as_of"], _git_commit()))
            run_id, round_id = cur.fetchone()
            execute_values(cur, "INSERT INTO ml.recs_u2i(run_id, user_id, rank, product_id) VALUES %s",
                           [(run_id, int(r.user_id), int(r.rank), int(r.product_id))
                            for r in u2i.itertuples(index=False)], page_size=10000)
            execute_values(cur, "INSERT INTO ml.recs_i2i(run_id, source_product_id, rank, product_id) VALUES %s",
                           [(run_id, int(r.product_id), int(r.rank), int(r.similar_id))
                            for r in i2i.itertuples(index=False)], page_size=10000)
        print(f"run_id = {run_id} (round {round_id}): {len(u2i)} u2i rows, {len(i2i)} i2i rows")
        if score:
            with conn.cursor() as cur:
                cur.execute("SELECT * FROM eval.score_run(%s)", (run_id,))
                for metric, value, info in cur.fetchall():
                    print(f"  {metric:28s} {value if value is not None else '':<12} {info or ''}")
                cur.execute("SELECT used_today, daily_quota, left_today FROM eval.my_quota")
                q = cur.fetchone()
                if q:
                    print(f"quota: used {q[0]} of {q[1]} today, {q[2]} left")
            conn.commit()
        return run_id
    finally:
        conn.close()


def submit_csv(cfg: dict, a) -> int | None:
    d = Path(a.from_csv)
    u2i = pd.read_csv(d / "user_recommendations.csv")
    i2i = pd.read_csv(d / "similar_items.csv")
    info = json.loads((d / "meta.json").read_text())
    data = load_db(cfg, verbose=True)
    if data.meta.get("round_id") != info["meta"].get("round_id"):
        raise SystemExit(f"CSV was built for round {info['meta'].get('round_id')}, current round is "
                         f"{data.meta.get('round_id')}: rebuild it")
    k = k_from(data, cfg)
    problems = validate(u2i, i2i, data.test_users.user_id.to_numpy(), data.test_items.product_id.to_numpy(),
                        set(info["new_items"]), k)
    for p in problems:
        print("WARNING:", p)
    if problems:
        raise SystemExit("fix the problems above before writing a run")
    if a.dry_run:
        print("dry run: nothing written")
        return None
    return write_run(cfg, a.run_name, u2i, i2i, info["meta"], info["params"], a.score)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", required=True, help="model_name in ml.model_runs")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--source", choices=["db", "synthetic"], default="db")
    ap.add_argument("--dry-run", action="store_true", help="do not write to the DB")
    ap.add_argument("--score", action="store_true", help="call eval.score_run after writing")
    ap.add_argument("--save-csv", default=None, help="also save both tables to this folder")
    ap.add_argument("--from-csv", default=None, help="skip building: write tables saved earlier with --save-csv")
    a = ap.parse_args(argv)

    cfg = load_config(a.config, a.set)
    if a.from_csv:
        return submit_csv(cfg, a)
    t0 = time.time()
    data = make_synthetic() if a.source == "synthetic" else load_db(cfg, verbose=True)
    k = k_from(data, cfg)
    now = to_ts(data.meta["as_of"], end_of_day=True)
    users = data.test_users.user_id.to_numpy()
    targets = data.test_items.product_id.to_numpy()
    print(f"round {data.meta.get('round_id')}, data as_of {data.meta['as_of']}, k={k}: "
          f"{len(users)} test users, {len(targets)} test items")
    u2i, i2i, ctx = run_all(data, cfg, now, users, targets, k)
    print(f"built in {time.time() - t0:.1f}s")

    new_items = set(int(x) for x in ctx.space.ids[ctx.is_new])
    problems = validate(u2i, i2i, users, targets, new_items, k)
    for p in problems:
        print("WARNING:", p)
    print(f"new items share in u2i: {u2i.product_id.isin(new_items).mean():.3f}")
    meta = dict(data.meta, train_from=str(data.events.event_ts.min().date()) if len(data.events) else None)
    params = {k_: cfg[k_] for k_ in ("text", "struct", "item_vector", "i2i", "u2i")}

    if a.save_csv:
        d = Path(a.save_csv); d.mkdir(parents=True, exist_ok=True)
        u2i.to_csv(d / "user_recommendations.csv", index=False)
        i2i.to_csv(d / "similar_items.csv", index=False)
        (d / "meta.json").write_text(json.dumps(dict(run_name=a.run_name, overrides=a.set, meta=meta, params=params,
                                                     new_items=sorted(new_items)), default=str))
        print(f"saved to {d}/")
    if a.dry_run or a.source == "synthetic":
        print("dry run: nothing written")
        return None
    if problems:
        raise SystemExit("fix the problems above before writing a run")
    return write_run(cfg, a.run_name, u2i, i2i, meta, params, a.score)


if __name__ == "__main__":
    main()
