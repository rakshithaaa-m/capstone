"""
Stage 40 -- grouped 5-fold drive-holdout validation (requested at Review 3).

Question: does the model generalise to drives whose history it has never seen,
or does its 2026 test result depend on having trained on the same drives'
earlier (healthy) rows?

Design (fixed before any fold result was seen)
  population  every serial number with at least one row in the training window
              (2013-04-10 .. 2025-06-16)
  folds       population shuffled with seed 42 and dealt into 5 equal groups (k = 5);
              the assignment is saved to results_drive_holdout/drive_folds.csv so
              the removed drives are known
  train       for fold k: the shipped training sample (train_resampled_A.parquet,
              all positives + 10 negatives per positive) with EVERY row of fold-k
              drives removed; same 212 features, same Optuna parameters, same five
              seeds; nothing re-tuned
  test        2026-01-01 .. 2026-06-16, real failure rate, timestamps unchanged;
              each fold-k drive is scored only by the fold-k ensemble, which never
              saw any of its rows
  baseline    the shipped model (arm A, trained on all drives) on the SAME rows:
              a paired comparison, so drive mix, age and period are identical
  metrics     drive-day AUPRC (and x chance), drive-level ROC-AUC (latest row per
              drive vs ever positive, as in Stage 35), share of failing drives with
              a HIGH / HIGH+MEDIUM day in their warning window (validation cutoffs
              0.721 / 0.033), precision and recall at the 0.73 alert threshold;
              per fold, mean +- SD over folds, and pooled
  excluded    the 44,272 test drives first seen after the training window: they
              belong to no fold (reported separately, see FINDINGS)

    python 40_drive_holdout_cv.py assign
    python 40_drive_holdout_cv.py train
    python 40_drive_holdout_cv.py predict
    python 40_drive_holdout_cv.py evaluate
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

TARGET = "failure_within_14d"
TRAIN_END = pd.Timestamp("2025-06-16")
TEST_END = pd.Timestamp("2026-06-16")
K = 5
SEED = 42
HIGH, MEDIUM, ALERT = 0.7211253046989441, 0.03253363445401192, 0.73

PROCESSED = Path("data/processed")
TRAIN_SOURCES = [PROCESSED / "features_train.parquet", PROCESSED / "features_val.parquet",
                 PROCESSED / "features_test.parquet"]
SAMPLE = PROCESSED / "retrain2026" / "train_resampled_A.parquet"
FRESH = PROCESSED / "fresh2026" / "features"
PREDS_A = PROCESSED / "retrain2026" / "preds_test_A.parquet"
MODELS = Path("models_drive_holdout")
OUT = Path("results_drive_holdout")
FOLDS = OUT / "drive_folds.csv"
SCORES = OUT / "test_scores.parquet"


def feature_cols() -> list[str]:
    return json.load(open("models/lgbm_feature_cols.json"))["feature_cols"]


def seeds() -> list[int]:
    return json.load(open("models/lgbm_ensemble_seeds.json"))["seeds"]


def assign() -> None:
    OUT.mkdir(exist_ok=True)
    con = duckdb.connect()
    src = ", ".join(f"'{p.as_posix()}'" for p in TRAIN_SOURCES)
    serials = con.execute(
        f"SELECT DISTINCT serial_number FROM read_parquet([{src}]) "
        f"WHERE CAST(date AS DATE) <= DATE '{TRAIN_END.date()}' ORDER BY serial_number").df()["serial_number"]
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(serials))
    fold = np.empty(len(serials), dtype=np.int8)
    fold[order] = np.arange(len(serials)) % K + 1
    pd.DataFrame({"serial_number": serials.to_numpy(), "fold": fold}).to_csv(FOLDS, index=False)
    print(f"[ASSIGN] {len(serials):,} training-window drives -> {K} folds "
          f"{np.bincount(fold)[1:].tolist()} -> {FOLDS}", flush=True)


def train() -> None:
    feats = feature_cols()
    params = json.load(open("models/lgbm_best_params.json"))
    folds = pd.read_csv(FOLDS).set_index("serial_number")["fold"]
    df = pd.read_parquet(SAMPLE, columns=["serial_number", TARGET] + feats)
    df_fold = df["serial_number"].map(folds).to_numpy()
    if np.isnan(df_fold.astype(float)).any():
        raise ValueError("training sample contains a drive with no fold")
    X = df[feats].astype("float32").to_numpy()
    y = df[TARGET].astype(int).to_numpy()
    del df
    log = []
    for k in range(1, K + 1):
        keep = df_fold != k
        out = MODELS / f"fold{k}"
        out.mkdir(parents=True, exist_ok=True)
        print(f"[TRAIN fold {k}] {keep.sum():,} rows ({int(y[keep].sum()):,} positives); "
              f"removed {(~keep).sum():,} rows of held-out drives", flush=True)
        log.append({"fold": k, "train_rows": int(keep.sum()), "train_pos": int(y[keep].sum()),
                    "removed_rows": int((~keep).sum()), "removed_pos": int(y[~keep].sum())})
        for s in seeds():
            path = out / f"lgbm_model_seed{s}.txt"
            if path.exists():
                continue
            t0 = time.time()
            m = lgb.LGBMClassifier(**params, objective="binary", metric="average_precision",
                                   verbosity=-1, random_state=s)
            m.fit(X[keep], y[keep])
            m.booster_.save_model(str(path))
            print(f"[TRAIN fold {k}] seed {s} fitted in {(time.time() - t0) / 60:.1f} min", flush=True)
    pd.DataFrame(log).to_csv(OUT / "train_sizes.csv", index=False)


def predict() -> None:
    feats = feature_cols()
    folds = pd.read_csv(FOLDS).set_index("serial_number")["fold"]
    boosters = {k: [lgb.Booster(model_file=str(MODELS / f"fold{k}" / f"lgbm_model_seed{s}.txt"))
                    for s in seeds()] for k in range(1, K + 1)}
    parts, t0 = [], time.time()
    for fp in sorted(FRESH.glob("part_*.parquet")):
        df = pd.read_parquet(fp, columns=["serial_number", "date", TARGET] + feats)
        df["date"] = pd.to_datetime(df["date"])
        df = df[df["date"] <= TEST_END]
        f = df["serial_number"].map(folds)
        df = df[f.notna()]
        f = f[f.notna()].astype(int).to_numpy()
        X = df[feats].astype("float32").to_numpy()
        p = np.zeros(len(df), dtype="float64")
        for k in range(1, K + 1):
            m = f == k
            if m.any():
                p[m] = np.mean([b.predict(X[m], num_threads=0) for b in boosters[k]], axis=0)
        parts.append(pd.DataFrame({"serial_number": df["serial_number"].to_numpy(),
                                   "date": df["date"].to_numpy(), "fold": f.astype("int8"),
                                   "y": df[TARGET].astype("int8").to_numpy(),
                                   "p_holdout": p.astype("float32")}))
        print(f"[PREDICT] {fp.name} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    pd.concat(parts, ignore_index=True).to_parquet(SCORES, index=False)
    print(f"[SAVE] {SCORES}", flush=True)


def metrics(df: pd.DataFrame, col: str) -> dict:
    y, p = df["y"].to_numpy(), df[col].to_numpy()
    prev = y.mean()
    ap = average_precision_score(y, p)
    alert = p >= ALERT
    tp = int((alert & (y == 1)).sum())
    g = df.groupby("serial_number", sort=False)
    last = df.sort_values("date").groupby("serial_number")[col].last()
    ever = g["y"].max()
    win = df[df["y"] == 1].groupby("serial_number")[col].max()   # best score inside the warning window
    return {"auprc": ap, "x_chance": ap / prev,
            "drive_roc_auc": roc_auc_score(ever.to_numpy(), last.reindex(ever.index).to_numpy()),
            "high_catch": float((win >= HIGH).mean()), "high_med_catch": float((win >= MEDIUM).mean()),
            "precision_at_alert": tp / max(int(alert.sum()), 1), "recall_at_alert": tp / int(y.sum())}


def evaluate() -> None:
    s = pd.read_parquet(SCORES)
    a = pd.read_parquet(PREDS_A, columns=["serial_number", "date", "p_A"])
    a["date"] = pd.to_datetime(a["date"])
    df = s.merge(a, on=["serial_number", "date"], how="left", validate="one_to_one")
    if df["p_A"].isna().any():
        raise ValueError(f"{int(df['p_A'].isna().sum())} held-out rows have no shipped-model score")
    rows = []
    for k in list(range(1, K + 1)) + ["pooled"]:
        d = df if k == "pooled" else df[df["fold"] == k]
        base = {"fold": k, "drives": d["serial_number"].nunique(), "drive_days": len(d),
                "failing_drives": int(d.groupby("serial_number")["y"].max().sum())}
        for col, name in (("p_holdout", "unseen"), ("p_A", "seen")):
            rows.append({**base, "model": name, **metrics(d, col)})
        print(f"[EVAL] fold {k} done", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "fold_metrics.csv", index=False)
    per = res[res["fold"] != "pooled"]
    summary = per.groupby("model").agg(["mean", "std"]).drop(columns=["fold"], level=0, errors="ignore")
    summary.to_csv(OUT / "summary_mean_sd.csv")
    pd.set_option("display.width", 220)
    print(res.round(4).to_string(index=False))
    print(summary.round(4).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["assign", "train", "predict", "evaluate", "all"])
    stage = ap.parse_args().stage
    for name, fn in (("assign", assign), ("train", train), ("predict", predict), ("evaluate", evaluate)):
        if stage in (name, "all"):
            fn()
