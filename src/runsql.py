"""Run a .sql file statement by statement (no psql needed) and save every result to CSV.

    python -m src.runsql sql/01_audit_catalog.sql --out reports/audit
    python -m src.runsql sql/03_check_run.sql --param run_id=123
    python -m src.runsql sql/00_baseline.sql
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

from .data import connect


def split_sql(text: str) -> list[str]:
    text = re.sub(r"--[^\n]*", "", text)          # drop comments (no '--' inside our strings)
    return [s.strip() for s in text.split(";") if s.strip()]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--out", default=None, help="folder for result CSVs")
    ap.add_argument("--param", action="append", default=[], help="name=value, replaces :name")
    a = ap.parse_args(argv)

    stmts = split_sql(Path(a.file).read_text(encoding="utf-8"))
    for p in a.param:
        k, v = p.split("=", 1)
        stmts = [re.sub(rf":{k}\b", v, s) for s in stmts]
    out = Path(a.out) if a.out else None
    if out:
        out.mkdir(parents=True, exist_ok=True)
    conn = connect()
    try:
        for i, s in enumerate(stmts, 1):
            print(f"\n-- [{i}/{len(stmts)}] {' '.join(s.split())[:90]}")
            with conn.cursor() as cur:
                cur.execute(s)
                if cur.description:
                    df = pd.DataFrame(cur.fetchall(), columns=[d[0] for d in cur.description])
                    print(df.head(30).to_string(index=False))
                    if out:
                        df.to_csv(out / f"{Path(a.file).stem}_{i:02d}.csv", index=False)
                else:
                    print(f"ok, {cur.rowcount} rows affected")
            conn.commit()
    finally:
        conn.close()


if __name__ == "__main__":
    main()
