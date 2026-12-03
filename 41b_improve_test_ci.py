"""
Stage 41b -- confirmation test for the adopted improvement candidate (C2), finishing Stage 41's
`test` step on the scores it already saved (data/processed/improve/test_scores_C2.parquet).

Same quantities as 41_improve_study.test(): AUPRC of the shipped model and of C2 on 2026 at real
prevalence, and a 95% drive-cluster bootstrap CI (200 resamples, seed 42) of the difference. Faster:
each score column is sorted once and the resamples only change the drive weights.

    python 41b_improve_test_ci.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

SCORES = Path("data/processed/improve/test_scores_C2.parquet")
OUT = Path("results_improve")
SEED = 42
B = 200


def prepare(p: np.ndarray):
    o = np.argsort(-p, kind="mergesort")
    ps = p[o]
    last = np.r_[np.nonzero(np.diff(ps))[0], len(ps) - 1]
    return o, last


def ap_sorted(o, last, y, w) -> float:
    ws, ys = w[o], y[o]
    tp = np.cumsum(ws * ys)[last]
    fp = np.cumsum(ws * (1 - ys))[last]
    prec = tp / np.maximum(tp + fp, 1e-300)
    rec = tp / tp[-1]
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def main() -> None:
    df = pd.read_parquet(SCORES, columns=["serial_number", "y", "p_A", "p_new"])
    y = df["y"].to_numpy().astype(np.float64)
    codes, uniq = pd.factorize(df["serial_number"])
    oa, la = prepare(df["p_A"].to_numpy())
    on, ln = prepare(df["p_new"].to_numpy())
    del df
    one = np.ones(len(y))
    ap_a, ap_n = ap_sorted(oa, la, y, one), ap_sorted(on, ln, y, one)
    print(f"[TEST] shipped {ap_a:.4f}  C2 {ap_n:.4f}  diff {ap_n - ap_a:+.4f}", flush=True)
    rng = np.random.default_rng(SEED)
    diffs = []
    for b in range(B):
        w = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))[codes].astype(np.float64)
        diffs.append(ap_sorted(on, ln, y, w) - ap_sorted(oa, la, y, w))
        if (b + 1) % 50 == 0:
            print(f"[BOOT] {b + 1}/{B}", flush=True)
    diffs = np.array(diffs)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    res = {"adopted": "C2", "rows": int(len(y)), "positives": int(y.sum()), "drives": int(len(uniq)),
           "test_auprc_shipped": ap_a, "test_auprc_new": ap_n, "diff": ap_n - ap_a,
           "diff_ci95": [float(lo), float(hi)], "share_of_resamples_new_better": float((diffs > 0).mean()),
           "bootstrap": f"drive-cluster, B={B}, seed {SEED}"}
    json.dump(res, open(OUT / "test.json", "w"), indent=2)
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
