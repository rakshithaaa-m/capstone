"""Base-paper comparison: RUL regression on failing drives (Ding et al., ISPA 2024).

Protocol fixed in results_basepaper/PREREGISTRATION.md (written before any model here was trained).

  python 45_base_paper_rul.py extract      # one pass over features_train.parquet -> rows.parquet
  python 45_base_paper_rul.py fit          # V0 / V1 / V2 on ST4000DM000, writes results
  python 45_base_paper_rul.py secondary    # other base-paper Table II models + transfer (optional)
"""
import json
import sys
import time
from pathlib import Path

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd

OUT = Path("results_basepaper")
OUT.mkdir(exist_ok=True)
ROWS = Path("data/processed/basepaper/rows.parquet")
SRC = "data/processed/features_train.parquet"
FEATS = json.load(open("models/lgbm_feature_cols.json"))["feature_cols"]
CORE = ["smart_5_raw", "smart_187_raw", "smart_188_raw", "smart_197_raw", "smart_198_raw",
        "smart_9_raw", "smart_194_raw", "smart_1_raw", "smart_7_raw", "smart_241_raw", "smart_242_raw"]
TABLE2 = ["ST4000DM000", "ST12000NM0007", "ST3000DM001", "ST8000NM0055", "ST8000DM002",
          "ST12000NM0008", "ST31500341AS", "ST31500541AS"]
PAPER = {"ST4000DM000": (5.04, 2.74), "ST12000NM0007": (5.81, 3.02), "ST3000DM001": (3.69, 1.61),
         "ST8000NM0055": (5.89, 2.75), "ST8000DM002": (5.86, 2.70), "ST12000NM0008": (5.76, 2.69),
         "ST31500341AS": (5.74, 3.57), "ST31500541AS": (4.88, 2.30)}
SEEDS = [42, 7, 13, 99, 23]
PARAMS = dict(objective="regression", learning_rate=0.03, num_leaves=63, min_child_samples=50,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, verbose=-1, n_jobs=10)
B = 1000
BOOT_SEED = 20261207


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ------------------------------------------------------------------ extract
def extract():
    ROWS.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute("SET memory_limit='9GB'; SET threads=8; SET preserve_insertion_order=false")
    cols = ", ".join(f'"{c}"' for c in FEATS)
    models = ", ".join(f"'{m}'" for m in TABLE2)
    log("scanning", SRC)
    con.execute(f"""
        COPY (
          SELECT serial_number, model, CAST(date AS DATE) AS date, CAST(rul_days AS INTEGER) AS rul_days,
                 CAST(date AS DATE) + CAST(rul_days AS INTEGER) AS failure_date, {cols}
          FROM read_parquet('{SRC}')
          WHERE model IN ({models}) AND is_censored = 0 AND rul_days BETWEEN 1 AND 60
        ) TO '{ROWS.as_posix()}' (FORMAT PARQUET)
    """)
    n = con.execute(f"SELECT model, COUNT(*), COUNT(DISTINCT serial_number) FROM read_parquet('{ROWS.as_posix()}') "
                    f"GROUP BY 1 ORDER BY 2 DESC").fetchall()
    for r in n:
        log(*r)


# ------------------------------------------------------------------ helpers
def split(df):
    fd = pd.to_datetime(df["failure_date"])
    s = np.where(fd <= "2019-12-31", "train", np.where(fd <= "2020-12-31", "val",
                 np.where(fd <= "2023-03-31", "test", "after")))
    return pd.Series(s, index=df.index)


def add_window_norm(df):
    """V2: min-max scale core SMART columns per drive over the whole 60-day window (uses future rows)."""
    out = df.copy()
    for c in CORE:
        if c not in out.columns:
            continue
        g = out.groupby("serial_number")[c]
        lo, hi = g.transform("min"), g.transform("max")
        out[c + "_winnorm"] = np.where(hi > lo, (out[c] - lo) / (hi - lo).replace(0, np.nan), 0.0)
    return out


def fit_predict(tr, va, te_list, feats):
    preds = [np.zeros(len(t)) for t in te_list]
    pva = np.zeros(len(va))
    iters = []
    for s in SEEDS:
        p = dict(PARAMS, seed=s)
        dtr = lgb.Dataset(tr[feats], tr["rul_days"])
        dva = lgb.Dataset(va[feats], va["rul_days"], reference=dtr)
        m = lgb.train(p, dtr, num_boost_round=5000, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
        iters.append(m.best_iteration)
        pva += m.predict(va[feats], num_iteration=m.best_iteration) / len(SEEDS)
        for i, t in enumerate(te_list):
            preds[i] += m.predict(t[feats], num_iteration=m.best_iteration) / len(SEEDS)
        ptr = None
    return pva, [np.clip(p, 1, 60) for p in preds], iters


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def mae(y, p):
    return float(np.mean(np.abs(y - p)))


def boot(df, pred_cols):
    """Drive-clustered bootstrap CIs for RMSE and MAE of each prediction column."""
    rng = np.random.default_rng(BOOT_SEED)
    codes, uniq = pd.factorize(df["serial_number"])
    n = len(uniq)
    y = df["rul_days"].to_numpy(float)
    se = {c: np.bincount(codes, (y - df[c].to_numpy()) ** 2, n) for c in pred_cols}
    ae = {c: np.bincount(codes, np.abs(y - df[c].to_numpy()), n) for c in pred_cols}
    cnt = np.bincount(codes, minlength=n).astype(float)
    res = {c: {"rmse": [], "mae": []} for c in pred_cols}
    for _ in range(B):
        w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        tot = (w * cnt).sum()
        for c in pred_cols:
            res[c]["rmse"].append(np.sqrt((w * se[c]).sum() / tot))
            res[c]["mae"].append((w * ae[c]).sum() / tot)
    return {c: {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in d.items()}
            for c, d in res.items()}


# ------------------------------------------------------------------ fit
def run_model(df, name, do_v2=True, extra_tests=None):
    df = df.copy()
    df["set"] = split(df)
    tr, va, te = (df[df["set"] == k].reset_index(drop=True) for k in ("train", "val", "test"))
    sizes = {k: {"rows": int(len(x)), "drives": int(x["serial_number"].nunique())}
             for k, x in (("train", tr), ("val", va), ("test", te))}
    log(name, sizes)
    res = {"model": name, "sizes": sizes, "paper_test_rmse_mae": PAPER.get(name)}
    mean_rul = float(tr["rul_days"].mean())
    te["V0"] = mean_rul
    feats = [f for f in FEATS if f in df.columns]
    pva, (pte, *pextra), iters = fit_predict(tr, va, [te] + (extra_tests or []), feats)
    te["V1"] = pte
    res["V1_best_iterations"] = iters
    res["V1_val_rmse"] = rmse(va["rul_days"], np.clip(pva, 1, 60))
    cols = ["V0", "V1"]
    if do_v2:
        dfn = add_window_norm(df)
        trn, van, ten = (dfn[dfn["set"] == k].reset_index(drop=True) for k in ("train", "val", "test"))
        f2 = feats + [c + "_winnorm" for c in CORE if c + "_winnorm" in dfn.columns]
        pva2, (pte2,), iters2 = fit_predict(trn, van, [ten], f2)
        assert (ten["serial_number"].values == te["serial_number"].values).all()
        te["V2"] = pte2
        res["V2_best_iterations"] = iters2
        res["V2_val_rmse"] = rmse(va["rul_days"], np.clip(pva2, 1, 60))
        cols.append("V2")
    y = te["rul_days"].to_numpy(float)
    res["test"] = {c: {"rmse": rmse(y, te[c]), "mae": mae(y, te[c])} for c in cols}
    ci = boot(te, cols)
    for c in cols:
        res["test"][c]["rmse_ci"] = ci[c]["rmse"]; res["test"][c]["mae_ci"] = ci[c]["mae"]
    bands = [(1, 7), (8, 14), (15, 30), (31, 60)]
    res["test_rmse_by_band"] = {f"{a}-{b}": {c: rmse(y[(y >= a) & (y <= b)], te[c].to_numpy()[(y >= a) & (y <= b)])
                                            for c in cols} for a, b in bands}
    te[["serial_number", "date", "rul_days"] + cols].to_parquet(OUT / f"test_preds_{name}.parquet")
    return res, pextra


def fit():
    df = pd.read_parquet(ROWS)
    res, _ = run_model(df[df["model"] == "ST4000DM000"], "ST4000DM000")
    json.dump(res, open(OUT / "primary_ST4000DM000.json", "w"), indent=2)
    log(json.dumps(res["test"], indent=1))


def secondary():
    df = pd.read_parquet(ROWS)
    df["set"] = split(df)
    others = []
    for m in TABLE2[1:]:
        d = df[df["model"] == m]
        n = {k: d.loc[d["set"] == k, "serial_number"].nunique() for k in ("train", "val", "test")}
        log(m, n)
        if min(n.values()) < 30:
            others.append({"model": m, "skipped": f"fewer than 30 failing drives in a set: {n}"})
            continue
        r, _ = run_model(d.drop(columns="set"), m, do_v2=False)
        others.append(r)
    # transfer: ST4000DM000-trained V1 applied to other models' test windows
    base = df[df["model"] == "ST4000DM000"].drop(columns="set")
    tests = [df[(df["model"] == m) & (df["set"] == "test")].reset_index(drop=True) for m in TABLE2[1:]]
    keep = [i for i, t in enumerate(tests) if t["serial_number"].nunique() >= 30]
    _, pex = run_model(base, "ST4000DM000_for_transfer", do_v2=False, extra_tests=[tests[i] for i in keep])
    transfer = []
    for i, p in zip(keep, pex):
        y = tests[i]["rul_days"].to_numpy(float)
        transfer.append({"model": TABLE2[1:][i], "drives": int(tests[i]["serial_number"].nunique()),
                         "rmse": rmse(y, p), "mae": mae(y, p)})
    json.dump({"per_model": others, "transfer_from_ST4000DM000": transfer},
              open(OUT / "secondary.json", "w"), indent=2)
    log(json.dumps(transfer, indent=1))


if __name__ == "__main__":
    {"extract": extract, "fit": fit, "secondary": secondary}[sys.argv[1]]()
