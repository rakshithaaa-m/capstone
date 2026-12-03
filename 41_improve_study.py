"""
Stage 41 -- improvement study (pre-registered: results_improve/PREREGISTRATION.md).

Can the shipped LightGBM ensemble be improved without new features? Candidates are selected
on validation only; the 2026 test is used once, for the adopted candidate.

    python 41_improve_study.py valsample     # validation selection sample (weighted)
    python 41_improve_study.py resample20    # fresh 1:20 training sample
    python 41_improve_study.py candidates    # C0, C1, C3a, C3b, C4a, C4b
    python 41_improve_study.py tune          # Optuna (resumable), then C2
    python 41_improve_study.py decide        # C5 if any component helped; adoption rule
    python 41_improve_study.py test          # adopted candidate vs shipped model on 2026
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

TARGET = "failure_within_14d"
TRAIN_END = pd.Timestamp("2025-06-16")
VAL_START, VAL_END = pd.Timestamp("2025-07-01"), pd.Timestamp("2025-12-17")
TEST_END = pd.Timestamp("2026-06-16")
VAL_NEG_RATE = 0.02
MARGIN = 0.003
SEED = 42
BATCH = 500_000

PROCESSED = Path("data/processed")
TRAIN_SOURCES = [PROCESSED / "features_train.parquet", PROCESSED / "features_val.parquet",
                 PROCESSED / "features_test.parquet"]
SAMPLE_A = PROCESSED / "retrain2026" / "train_resampled_A.parquet"
WORK = PROCESSED / "improve"
SAMPLE_20 = WORK / "train_resampled_20.parquet"
VALS = WORK / "val_sample.parquet"
FRESH = PROCESSED / "fresh2026" / "features"
PREDS_A = PROCESSED / "retrain2026" / "preds_test_A.parquet"
MODELS = Path("models_improve")
OUT = Path("results_improve")


def feats() -> list[str]:
    return json.load(open("models/lgbm_feature_cols.json"))["feature_cols"]


def seeds() -> list[int]:
    return json.load(open("models/lgbm_ensemble_seeds.json"))["seeds"]


def base_params() -> dict:
    return json.load(open("models/lgbm_best_params.json"))


def wap(y: np.ndarray, p: np.ndarray, w: np.ndarray | None = None) -> float:
    """Weighted average precision, identical to sklearn's step-wise definition (ties grouped)."""
    if w is None:
        w = np.ones(len(y))
    o = np.argsort(-p, kind="mergesort")
    ps, ys, ws = p[o], y[o], w[o]
    last = np.r_[np.nonzero(np.diff(ps))[0], len(ps) - 1]
    tp = np.cumsum(ws * ys)[last]
    fp = np.cumsum(ws * (1 - ys))[last]
    prec = tp / np.maximum(tp + fp, 1e-300)
    rec = tp / tp[-1]
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


# ----------------------------------------------------------------------- data
def valsample() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    f = feats()
    rng = np.random.default_rng(SEED)
    parts = []
    for batch in pq.ParquetFile(PROCESSED / "features_test.parquet").iter_batches(
            batch_size=BATCH, columns=["serial_number", "date", TARGET] + f):
        df = batch.to_pandas()
        df["date"] = pd.to_datetime(df["date"])
        df = df[(df["date"] >= VAL_START) & (df["date"] <= VAL_END)]
        if df.empty:
            continue
        y = df[TARGET].to_numpy().astype(int)
        keep = (y == 1) | (rng.random(len(df)) < VAL_NEG_RATE)
        df = df[keep].copy()
        df["w"] = np.where(df[TARGET].to_numpy() == 1, 1.0, 1.0 / VAL_NEG_RATE)
        df[f] = df[f].astype("float32")
        parts.append(df)
    v = pd.concat(parts, ignore_index=True)
    v.to_parquet(VALS, index=False)
    print(f"[VALSAMPLE] {len(v):,} rows, {int(v[TARGET].sum()):,} positives -> {VALS}", flush=True)


def resample20() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    f = feats()
    keys = ["serial_number", "date", "model"]
    a = pq.ParquetFile(SAMPLE_A).metadata.num_rows
    n_pos, n = 388_417, 616_441_524            # Stage 29 resample log
    keep_prob = 20 * n_pos / (n - n_pos)
    rng = np.random.default_rng(SEED + 20)
    writer, t0 = None, time.time()
    tmp = SAMPLE_20.with_suffix(".tmp")
    for path in TRAIN_SOURCES:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=BATCH, columns=keys + [TARGET] + f):
            df = batch.to_pandas()
            df["date"] = pd.to_datetime(df["date"])
            df = df[df["date"] <= TRAIN_END]
            if df.empty:
                continue
            pos = df[TARGET].to_numpy() == 1
            df = df[pos | (rng.random(len(df)) < keep_prob)]
            df[f] = df[f].astype("float32")
            df[TARGET] = df[TARGET].astype("int8")
            t = pa.Table.from_pandas(df[keys + [TARGET] + f], preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(tmp, t.schema)
            writer.write_table(t.cast(writer.schema))
        print(f"[RESAMPLE20] {path.name} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    writer.close()
    tmp.replace(SAMPLE_20)
    print(f"[SAVE] {SAMPLE_20} (1:10 sample had {a:,} rows)", flush=True)


def load_train(kind: str):
    f = feats()
    src = SAMPLE_20 if kind == "r20" else SAMPLE_A
    df = pd.read_parquet(src, columns=["date", TARGET] + f)
    if kind == "r5":
        rng = np.random.default_rng(SEED + 5)
        y = df[TARGET].to_numpy()
        df = df[(y == 1) | (rng.random(len(df)) < 0.5)]
    X = df[f].astype("float32").to_numpy()
    y = df[TARGET].astype(int).to_numpy()
    age = ((TRAIN_END - pd.to_datetime(df["date"])).dt.days / 365.25).to_numpy()
    return X, y, age


def load_val():
    v = pd.read_parquet(VALS)
    return v[feats()].to_numpy(), v[TARGET].astype(int).to_numpy(), v["w"].to_numpy()


# --------------------------------------------------------------------- models
def fit_ensemble(name: str, X, y, w, params: dict) -> float:
    out = MODELS / name
    out.mkdir(parents=True, exist_ok=True)
    json.dump({"params": params, "weighted": w is not None}, open(out / "config.json", "w"), indent=2)
    Xv, yv, wv = load_val()
    preds = []
    for s in seeds():
        path = out / f"lgbm_model_seed{s}.txt"
        if not path.exists():
            t0 = time.time()
            m = lgb.LGBMClassifier(**params, objective="binary", verbosity=-1, random_state=s)
            m.fit(X, y, sample_weight=w)
            m.booster_.save_model(str(path))
            print(f"[{name}] seed {s} fitted in {(time.time() - t0) / 60:.1f} min", flush=True)
        preds.append(lgb.Booster(model_file=str(path)).predict(Xv, num_threads=0))
    singles = [wap(yv, p, wv) for p in preds]
    ap = wap(yv, np.mean(preds, axis=0), wv)
    res = {"candidate": name, "val_auprc": ap, "single_seed_min": min(singles),
           "single_seed_max": max(singles), "train_rows": int(len(y))}
    json.dump(res, open(out / "val.json", "w"), indent=2)
    print(f"[{name}] validation AUPRC {ap:.4f} (single seeds {min(singles):.4f}-{max(singles):.4f})", flush=True)
    return ap


def recency(age: np.ndarray, h: float) -> np.ndarray:
    return 0.5 ** (age / h)


def candidates() -> None:
    p0 = base_params()
    p1 = {**p0, "subsample_freq": 1}
    X, y, age = load_train("A")
    fit_ensemble("C0", X, y, None, p0)
    fit_ensemble("C1", X, y, None, p1)
    fit_ensemble("C3a", X, y, recency(age, 1.0), p0)
    fit_ensemble("C3b", X, y, recency(age, 3.0), p0)
    del X, y, age
    X, y, _ = load_train("r5")
    fit_ensemble("C4a", X, y, None, p0)
    del X, y
    X, y, _ = load_train("r20")
    fit_ensemble("C4b", X, y, None, p0)


def tune() -> None:
    OUT.mkdir(exist_ok=True)
    X, y, _ = load_train("A")
    Xv, yv, wv = load_val()

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 300, 2500),
            "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.1, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 255),
            "max_depth": trial.suggest_int("max_depth", 3, 12),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 200),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "subsample_freq": 1,
        }
        t0 = time.time()
        m = lgb.LGBMClassifier(**params, objective="binary", verbosity=-1, random_state=SEED)
        m.fit(X, y)
        ap = wap(yv, m.booster_.predict(Xv, num_threads=0), wv)
        print(f"[TUNE] trial {trial.number}: {ap:.4f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
        return ap

    study = optuna.create_study(direction="maximize", study_name="improve",
                                storage=f"sqlite:///{(OUT / 'optuna.db').as_posix()}",
                                sampler=optuna.samplers.TPESampler(seed=SEED), load_if_exists=True)
    left = 30 - len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])
    if left > 0:
        study.optimize(objective, n_trials=left)
    best = {**study.best_params, "subsample_freq": 1}
    json.dump(best, open(OUT / "c2_params.json", "w"), indent=2)
    study.trials_dataframe().to_csv(OUT / "optuna_trials.csv", index=False)
    print(f"[TUNE] best single-model validation AUPRC {study.best_value:.4f}: {best}", flush=True)
    fit_ensemble("C2", X, y, None, best)


def val_of(name: str) -> float:
    return json.load(open(MODELS / name / "val.json"))["val_auprc"]


def decide() -> None:
    v = {c: val_of(c) for c in ["C0", "C1", "C2", "C3a", "C3b", "C4a", "C4b"]}
    c0 = v["C0"]
    if v["C2"] > c0 and v["C2"] >= v["C1"]:
        params, comp = json.load(open(OUT / "c2_params.json")), ["C2"]
    elif v["C1"] > c0:
        params, comp = {**base_params(), "subsample_freq": 1}, ["C1"]
    else:
        params, comp = base_params(), []
    c3 = max(["C3a", "C3b"], key=v.get)
    h = {"C3a": 1.0, "C3b": 3.0}[c3] if v[c3] > c0 else None
    c4 = max(["C4a", "C4b"], key=v.get)
    kind = {"C4a": "r5", "C4b": "r20"}[c4] if v[c4] > c0 else "A"
    comp += ([c3] if h else []) + ([c4] if kind != "A" else [])
    if len(comp) >= 2:
        X, y, age = load_train(kind)
        v["C5"] = fit_ensemble("C5", X, y, recency(age, h) if h else None, params)
    best = max(v, key=v.get)
    adopted = best if v[best] >= c0 + MARGIN else None
    dec = {"val_auprc": v, "C5_components": comp if len(comp) >= 2 else None, "best": best,
           "gain_over_C0": v[best] - c0, "margin": MARGIN, "adopted": adopted}
    json.dump(dec, open(OUT / "decision.json", "w"), indent=2)
    print(json.dumps(dec, indent=2), flush=True)


def test() -> None:
    dec = json.load(open(OUT / "decision.json"))
    name = dec["adopted"]
    if name is None:
        print("[TEST] nothing adopted; the shipped model stays. Test not used.")
        return
    f = feats()
    boosters = [lgb.Booster(model_file=str(MODELS / name / f"lgbm_model_seed{s}.txt")) for s in seeds()]
    parts, t0 = [], time.time()
    for fp in sorted(FRESH.glob("part_*.parquet")):
        df = pd.read_parquet(fp, columns=["serial_number", "date", TARGET] + f)
        df["date"] = pd.to_datetime(df["date"])
        df = df[df["date"] <= TEST_END]
        X = df[f].astype("float32").to_numpy()
        parts.append(pd.DataFrame({"serial_number": df["serial_number"].to_numpy(),
                                   "date": df["date"].to_numpy(),
                                   "p_new": np.mean([b.predict(X, num_threads=0) for b in boosters], axis=0)
                                   .astype("float32")}))
        print(f"[TEST] {fp.name} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    s = pd.concat(parts, ignore_index=True)
    a = pd.read_parquet(PREDS_A, columns=["serial_number", "date", "y", "p_A"])
    a["date"] = pd.to_datetime(a["date"])
    df = a.merge(s, on=["serial_number", "date"], how="inner", validate="one_to_one")
    df.to_parquet(WORK / f"test_scores_{name}.parquet", index=False)
    y = df["y"].to_numpy().astype(int)
    pa_, pn = df["p_A"].to_numpy(), df["p_new"].to_numpy()
    ap_a, ap_n = wap(y, pa_), wap(y, pn)
    codes, uniq = pd.factorize(df["serial_number"])
    rng = np.random.default_rng(SEED)
    diffs = []
    for _ in range(200):
        m = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))[codes].astype(float)
        diffs.append(wap(y, pn, m) - wap(y, pa_, m))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    res = {"adopted": name, "rows": int(len(df)), "test_auprc_shipped": ap_a, "test_auprc_new": ap_n,
           "diff": ap_n - ap_a, "diff_ci95": [lo, hi]}
    json.dump(res, open(OUT / "test.json", "w"), indent=2)
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["valsample", "resample20", "candidates", "tune", "decide", "test"])
    st = ap.parse_args().stage
    {"valsample": valsample, "resample20": resample20, "candidates": candidates,
     "tune": tune, "decide": decide, "test": test}[st]()
