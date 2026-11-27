"""Reproducibility check on synthetic data (no DB, no .env needed).

    python -m src.repro                  # 2 runs, compare with reports/repro_reference.json
    python -m src.repro --save-env docs/qa_env.json   # also save environment + timings (QA)

Exit code 1 if the two runs differ, or the score is further than --tol from the reference.
Used by GitHub Actions (MLOps) and by the QA reproducibility report.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from importlib.metadata import version
from pathlib import Path

from .config import load_config
from .data import make_synthetic
from .evaluate import offline_eval

REFERENCE = Path("reports/repro_reference.json")
PACKAGES = ["numpy", "pandas", "scipy", "scikit-learn", "pyyaml"]


def environment() -> dict:
    return dict(python=platform.python_version(), os=f"{platform.system()} {platform.release()}",
                machine=platform.machine(), **{p: version(p) for p in PACKAGES})


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--tol", type=float, default=0.005)
    ap.add_argument("--save-env", help="write environment, timings and scores to this JSON file")
    ap.add_argument("--update-reference", action="store_true", help="(ML engineer) store the current score")
    a = ap.parse_args(argv)

    cfg = load_config(a.config, [])
    runs = []
    for _ in range(2):
        t0 = time.time()
        r = offline_eval(make_synthetic(), cfg, verbose=False)
        runs.append(dict(seconds=round(time.time() - t0, 2), score=round(r["score"], 6),
                         u2i=round(r["u2i_ndcg_at_10"], 6), i2i=round(r["i2i_ndcg_at_10"], 6)))
    env = environment()
    ref = json.loads(REFERENCE.read_text()) if REFERENCE.exists() else None
    same = runs[0]["score"] == runs[1]["score"]
    diff = abs(runs[0]["score"] - ref["score"]) if ref else 0.0
    ok = same and diff <= a.tol

    print("environment:", ", ".join(f"{k}={v}" for k, v in env.items()))
    for i, r in enumerate(runs, 1):
        print(f"run {i}: score={r['score']:.4f} u2i={r['u2i']:.4f} i2i={r['i2i']:.4f} time={r['seconds']}s")
    print(f"two runs identical: {same}")
    if ref:
        print(f"reference score {ref['score']:.4f} ({ref['env']['os']}, python {ref['env']['python']}); "
              f"difference {diff:.4f} (tolerance {a.tol})")
    print("REPRODUCIBLE" if ok else "NOT REPRODUCIBLE")

    if a.update_reference:
        REFERENCE.write_text(json.dumps(dict(score=runs[0]["score"], env=env), indent=2))
        print(f"reference saved to {REFERENCE}")
    if a.save_env:
        p = Path(a.save_env); p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(dict(env=env, runs=runs, reference=ref, reproducible=ok), indent=2))
        print(f"saved to {p}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
