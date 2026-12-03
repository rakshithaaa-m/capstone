"""
Stage 44 -- fresh out-of-time evaluation on Backblaze Q3 2026 (pre-registered:
results_q3_2026/PREREGISTRATION.md). Frozen models; nothing is refitted on Q3.

    python 44_fresh_q3_2026.py partition   # June 2026 history + Q3 raw CSVs -> 60 drive partitions
    python 44_fresh_q3_2026.py features    # features + scores (shipped and auto-retrained)
    python 44_fresh_q3_2026.py evaluate    # metrics, retrained comparison, drift months
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import time
from pathlib import Path

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score

RAW_Q2 = "data/raw/data_Q2_2026/**/*.csv"
RAW_Q3 = "data/raw/q3_2026/extracted/**/*.csv"
HIST_FROM = "2026-06-01"
Q3_START = pd.Timestamp("2026-07-01")
EVAL_END = pd.Timestamp("2026-09-16")
WORK = Path("data/processed/fresh_q3_2026")
OUT = Path("results_q3_2026")
N_PARTS = 60
TARGET = "failure_within_14d"
SEED = 42
REF_ALERT = 0.0063935345308002685
THR_A, THR_R = 0.73, json.load(open("results_autoretrain/promotion_request.json"))["challenger_threshold"]
HIGH, MED = 0.7211253046989441, 0.03253363445401192


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


s28 = _load("s28", "28_fresh_2026.py")
s43 = _load("s43", "43_auto_retrain.py")


def partition() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    schema = pq.read_schema(s28.HISTORY)
    sel = []
    for f in schema:
        name, t = f.name, str(f.type)
        if name == "date":
            sel.append("CAST(date AS TIMESTAMP) AS date")
        elif name == "failure":
            sel.append("COALESCE(TRY_CAST(failure AS BIGINT), 0) AS failure")
        elif t in ("large_string", "string"):
            sel.append(f'"{name}"')
        else:
            duck = {"int64": "BIGINT", "double": "DOUBLE", "float": "FLOAT", "bool": "BOOLEAN"}[t]
            sel.append(f'TRY_CAST("{name}" AS {duck}) AS "{name}"')
    con = s28._duck()
    t0 = time.time()
    out_dir = WORK / "partitions"
    con.execute(f"""
        COPY (
          SELECT {", ".join(sel)},
                 CASE WHEN CAST(date AS DATE) < DATE '2026-07-01' THEN '2026_Q2' ELSE '2026_Q3' END AS q,
                 CAST(hash(serial_number) % {N_PARTS} AS INTEGER) AS part
          FROM read_csv(['{RAW_Q2}', '{RAW_Q3}'], all_varchar=true, union_by_name=true)
          WHERE CAST(date AS DATE) >= DATE '{HIST_FROM}'
        ) TO '{out_dir.as_posix()}' (FORMAT parquet, PARTITION_BY (part), OVERWRITE_OR_IGNORE)""")
    con.execute(f"""
        COPY (
          SELECT serial_number, min(first_date) AS first_date FROM (
            SELECT serial_number, CAST(first_date AS DATE) AS first_date
              FROM read_parquet('data/processed/fresh2026/first_seen.parquet')
            UNION ALL
            SELECT serial_number, min(CAST(date AS DATE)) FROM read_csv('{RAW_Q3}', all_varchar=true,
                   union_by_name=true) GROUP BY serial_number
          ) GROUP BY serial_number
        ) TO '{(WORK / "first_seen.parquet").as_posix()}' (FORMAT parquet)""")
    n = con.execute(f"SELECT q, count(*), sum(failure) FROM read_parquet('{out_dir.as_posix()}/*/*.parquet') "
                    "GROUP BY q ORDER BY q").fetchall()
    print(f"[PARTITION] {n} ({(time.time() - t0) / 60:.1f} min)", flush=True)


def features() -> None:
    s03 = _load("s03", "03_build_targets_and_features.py")
    medians = pd.Series(json.load(open("data/processed/features_by_batch/_train_medians.json")))
    core = list(medians.index)
    first = pd.read_parquet(WORK / "first_seen.parquet").set_index("serial_number")["first_date"]
    fc = json.load(open("models/lgbm_feature_cols.json"))["feature_cols"]
    seeds = json.load(open("models/lgbm_ensemble_seeds.json"))["seeds"]
    A = [lgb.Booster(model_file=f"models_retrain2026/A/lgbm_model_seed{s}.txt") for s in seeds]
    R = [lgb.Booster(model_file=f"models_autoretrain/lgbm_model_seed{s}.txt") for s in seeds]
    (WORK / "scores").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for p in range(N_PARTS):
        out = WORK / "scores" / f"part_{p:02d}.parquet"
        if out.exists():
            continue
        df = pd.read_parquet(WORK / "partitions" / f"part={p}")
        df = s28.build_features(df, s03, medians, core, first)
        df = df[df["date"] >= Q3_START].reset_index(drop=True)
        X = df[fc].astype("float32").to_numpy()
        res = pd.DataFrame({"serial_number": df["serial_number"].to_numpy(), "date": df["date"].to_numpy(),
                            "model": df["model"].to_numpy(), "y": df[TARGET].astype("int8").to_numpy(),
                            "p_A": np.mean([b.predict(X, num_threads=0) for b in A], axis=0).astype("float32"),
                            "p_R": np.mean([b.predict(X, num_threads=0) for b in R], axis=0).astype("float32")})
        tmp = out.with_suffix(".tmp")
        res.to_parquet(tmp, index=False)
        tmp.replace(out)
        print(f"[FEATURES] part {p + 1}/{N_PARTS}: {len(res):,} rows, {int(res['y'].sum())} positives "
              f"({(time.time() - t0) / 60:.1f} min)", flush=True)


def psi(ref: np.ndarray, cur: np.ndarray) -> float:
    edges = np.quantile(ref, np.linspace(0, 1, 11))[1:-1]
    e = np.bincount(np.searchsorted(edges, ref, side="right"), minlength=10) / len(ref)
    a = np.bincount(np.searchsorted(edges, cur, side="right"), minlength=10) / len(cur)
    e, a = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))


def evaluate() -> None:
    OUT.mkdir(exist_ok=True)
    df = pd.read_parquet(WORK / "scores")
    df["date"] = pd.to_datetime(df["date"])
    ref = pd.read_parquet("data/processed/retrain2026/preds_val_A.parquet", columns=["p_A"])["p_A"].to_numpy()

    # drift months (labels not needed for alert ratio / PSI)
    drift = []
    for m, g in df.groupby(df["date"].dt.to_period("M")):
        ar, ps = float((g["p_A"] >= THR_A).mean() / REF_ALERT), psi(ref, g["p_A"].to_numpy())
        status = "RETRAIN" if ar >= 1.25 or ps >= 0.25 else "WARN" if ar >= 1.10 or ps >= 0.10 else "OK"
        drift.append({"month": str(m), "drive_days": len(g), "alert_ratio": ar, "psi": ps, "status": status})
    del ref

    d = df[df["date"] <= EVAL_END].sort_values(["serial_number", "date"]).reset_index(drop=True)
    y = d["y"].to_numpy().astype(float)
    codes, uniq = pd.factorize(d["serial_number"])
    res = {"window": [str(Q3_START.date()), str(EVAL_END.date())], "rows": int(len(d)),
           "positives": int(y.sum()), "drives": int(len(uniq)), "prevalence": float(y.mean())}
    pre = {c: s43.s41_prepare(d[c].to_numpy()) for c in ("p_A", "p_R")}
    one = np.ones(len(y))
    for c in ("p_A", "p_R"):
        res[f"auprc_{c}"] = s43.ap(*pre[c], y, one)
    res["lift_p_A"] = res["auprc_p_A"] / res["prevalence"]
    rng = np.random.default_rng(SEED)
    boots = []
    for _ in range(200):
        w = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))[codes].astype(float)
        boots.append((s43.ap(*pre["p_A"], y, w), s43.ap(*pre["p_R"], y, w)))
    boots = np.array(boots)
    res["auprc_p_A_ci95"] = [float(x) for x in np.percentile(boots[:, 0], [2.5, 97.5])]
    res["auprc_diff_R_minus_A"] = res["auprc_p_R"] - res["auprc_p_A"]
    res["auprc_diff_ci95"] = [float(x) for x in np.percentile(boots[:, 1] - boots[:, 0], [2.5, 97.5])]

    starts = np.r_[0, np.nonzero(np.diff(codes))[0] + 1]
    fail = np.maximum.reduceat(d["y"].to_numpy(), starts).astype(bool)
    last_A = d["p_A"].to_numpy()[np.r_[starts[1:] - 1, len(d) - 1]]
    res["failing_drives"] = int(fail.sum())
    res["drive_roc_auc_p_A"] = float(roc_auc_score(fail, last_A))
    for c in ("p_A", "p_R"):
        s = d[c].to_numpy()
        posmax = np.maximum.reduceat(np.where(d["y"].to_numpy() == 1, s, -np.inf), starts)
        allmax = np.maximum.reduceat(s, starts)
        ds = np.where(fail, posmax, allmax)
        h = ds[~fail]
        for far in (0.001, 0.005, 0.01):
            t = np.quantile(h, 1 - far, method="higher")
            res[f"fdr@{far:.1%}_{c}"] = float(np.mean(ds[fail] > t))
        if c == "p_A":
            res["high_capture"] = float(np.mean(posmax[fail] >= HIGH))
            res["high_med_capture"] = float(np.mean(posmax[fail] >= MED))
            last_high = float(np.mean(last_A >= HIGH))
            res["high_share_of_fleet_latest"] = last_high
    for c, thr in (("p_A", THR_A), ("p_R", THR_R)):
        al = d[c].to_numpy() >= thr
        tp = float((al & (y == 1)).sum())
        res[f"at_threshold_{c}"] = {"threshold": thr, "alert_ratio": float(al.mean() / REF_ALERT),
                                    "precision": tp / max(al.sum(), 1), "recall": tp / y.sum()}
    res["drift_months"] = drift
    json.dump(res, open(OUT / "results.json", "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("stage", choices=["partition", "features", "evaluate"])
    {"partition": partition, "features": features, "evaluate": evaluate}[a.parse_args().stage]()
