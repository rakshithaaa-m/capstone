"""
Stage 42 -- alarm-policy study: alarm voting and per-drive-model calibration on the shipped scores
(pre-registered: results_alarm/PREREGISTRATION.md). No retraining.

    python 42_alarm_policy.py select     # validation: all policies, adoption decision
    python 42_alarm_policy.py test       # 2026: adopted policy vs raw score, used once
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

P = Path("data/processed/retrain2026")
OUT = Path("results_alarm")
SEED = 42
GRID = [(2, 2), (2, 3), (3, 3), (2, 5), (3, 5), (4, 5), (5, 5), (3, 7), (4, 7), (5, 7), (7, 7)]
FARS = [0.001, 0.005, 0.01]
MIN_FAIL = 20
ADOPT_PP = 0.02
_s = importlib.util.spec_from_file_location("s41", "41_improve_study.py")
s41 = importlib.util.module_from_spec(_s)
_s.loader.exec_module(s41)


def load(split: str) -> pd.DataFrame:
    df = pd.read_parquet(P / f"preds_{split}_A.parquet", columns=["serial_number", "date", "model", "y", "p_A"])
    df = df.sort_values(["serial_number", "date"], kind="mergesort").reset_index(drop=True)
    df["code"] = pd.factorize(df["serial_number"])[0]
    df["y"] = df["y"].astype(np.int8)
    return df


def vote(s: np.ndarray, code: np.ndarray, k: int, n: int) -> np.ndarray:
    m = np.full((len(s), n), -np.inf, dtype=np.float32)
    m[:, 0] = s
    for j in range(1, n):
        same = np.r_[np.zeros(j, bool), code[j:] == code[:-j]]
        m[j:, j] = s[:-j]
        m[~same, j] = -np.inf
    return np.partition(m, n - k, axis=1)[:, n - k]


def drive_scores(score, y, code):
    """Per drive: failing flag, max score on label-1 rows (failing) / max score on all rows (healthy)."""
    starts = np.r_[0, np.nonzero(np.diff(code))[0] + 1]
    fail = np.maximum.reduceat(y, starts).astype(bool)
    allmax = np.maximum.reduceat(score, starts)
    posmax = np.maximum.reduceat(np.where(y == 1, score, -np.inf), starts)
    return fail, np.where(fail, posmax, allmax)


def fdr_at(fail, ds, far):
    h = ds[~fail]
    t = np.quantile(h, 1 - far, method="higher")
    return float(np.mean(ds[fail] > t)), float(np.mean(h > t))


def fit_calibration(df: pd.DataFrame, mask: np.ndarray):
    rng = np.random.default_rng(SEED)
    d = df[mask]
    keep = (d["y"].to_numpy() == 1) | (rng.random(len(d)) < 0.02)
    d = d[keep]
    w = np.where(d["y"].to_numpy() == 1, 1.0, 50.0)
    glob = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(d["p_A"], d["y"], sample_weight=w)
    nfail = d[d["y"] == 1].groupby("model")["serial_number"].nunique()
    per = {}
    for mdl in nfail[nfail >= MIN_FAIL].index:
        sel = (d["model"] == mdl).to_numpy()
        per[mdl] = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(
            d["p_A"].to_numpy()[sel], d["y"].to_numpy()[sel], sample_weight=w[sel])
    return glob, per


def apply_calibration(df: pd.DataFrame, cal, rows: np.ndarray) -> np.ndarray:
    glob, per = cal
    p = df["p_A"].to_numpy()
    out = np.zeros(len(df), dtype=np.float64)
    mdl = df["model"].to_numpy()
    done = np.zeros(len(df), bool)
    for m, iso in per.items():
        sel = rows & (mdl == m)
        out[sel] = iso.predict(p[sel])
        done |= sel
    rest = rows & ~done
    out[rest] = glob.predict(p[rest])
    return (out + 1e-6 * p).astype(np.float32)     # tie-break inside isotonic steps by the raw score


def evaluate(name, score, df) -> dict:
    fail, ds = drive_scores(score, df["y"].to_numpy(), df["code"].to_numpy())
    r = {"policy": name}
    for far in FARS:
        r[f"fdr@{far:.1%}"], r[f"far_real@{far:.1%}"] = fdr_at(fail, ds, far)
    return r


def select() -> None:
    OUT.mkdir(exist_ok=True)
    df = load("val")
    code, raw = df["code"].to_numpy(), df["p_A"].to_numpy().astype(np.float32)
    rows = [evaluate("P0", raw, df)]
    for k, n in GRID:
        rows.append(evaluate(f"V({k},{n})", vote(raw, code, k, n), df))
        print(rows[-1], flush=True)
    # cross-fitted per-model calibration
    rng = np.random.default_rng(SEED)
    half = rng.permutation(code.max() + 1) % 2
    h = half[code] == 0
    cal = np.zeros(len(df), np.float32)
    cal[~h] = apply_calibration(df, fit_calibration(df, h), ~h)[~h]
    cal[h] = apply_calibration(df, fit_calibration(df, ~h), h)[h]
    rows.append(evaluate("M", cal, df))
    print(rows[-1], flush=True)
    for k, n in GRID:
        rows.append(evaluate(f"M+V({k},{n})", vote(cal, code, k, n), df))
        print(rows[-1], flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "validation_policies.csv", index=False)
    key = "fdr@0.1%"
    p0 = float(res.loc[res["policy"] == "P0", key].iloc[0])
    best = res.sort_values(key, ascending=False).iloc[0]
    adopted = best["policy"] if best[key] >= p0 + ADOPT_PP else None
    dec = {"p0_fdr@0.1%": p0, "best": best["policy"], "best_fdr@0.1%": float(best[key]),
           "gain_pp": float(best[key] - p0) * 100, "adopt_rule_pp": ADOPT_PP * 100, "adopted": adopted}
    json.dump(dec, open(OUT / "decision.json", "w"), indent=2)
    print(res.round(4).to_string(index=False))
    print(json.dumps(dec, indent=2))


def policy_score(name: str, df: pd.DataFrame, val: pd.DataFrame | None) -> np.ndarray:
    code, raw = df["code"].to_numpy(), df["p_A"].to_numpy().astype(np.float32)
    base = raw
    if name.startswith("M"):
        allv = np.ones(len(val), bool)
        base = apply_calibration(df, fit_calibration(val, allv), np.ones(len(df), bool))
    if "V(" in name:
        k, n = map(int, name[name.index("V(") + 2:-1].split(","))
        base = vote(base, code, k, n)
    return base


def test() -> None:
    dec = json.load(open(OUT / "decision.json"))
    name = dec["adopted"]
    if name is None:
        print("[TEST] no policy adopted; raw score stays. Test not used.")
        return
    val = load("val") if name.startswith("M") else None
    df = load("test")
    code, y = df["code"].to_numpy(), df["y"].to_numpy()
    new = policy_score(name, df, val)
    del val
    raw = df["p_A"].to_numpy().astype(np.float32)
    f0, d0 = drive_scores(raw, y, code)
    f1, d1 = drive_scores(new, y, code)
    res = {"policy": name, "drives": int(len(f0)), "failing": int(f0.sum())}
    for far in FARS:
        res[f"raw_fdr@{far:.1%}"] = fdr_at(f0, d0, far)[0]
        res[f"new_fdr@{far:.1%}"] = fdr_at(f1, d1, far)[0]
    rng = np.random.default_rng(SEED)
    diffs = []
    for _ in range(200):
        i = rng.integers(0, len(f0), len(f0))
        diffs.append(fdr_at(f1[i], d1[i], 0.001)[0] - fdr_at(f0[i], d0[i], 0.001)[0])
    res["diff_fdr@0.1%"] = res["new_fdr@0.1%"] - res["raw_fdr@0.1%"]
    res["diff_ci95"] = [float(x) for x in np.percentile(diffs, [2.5, 97.5])]
    res["auprc_raw"] = s41.wap(y.astype(float), raw.astype(float))
    res["auprc_new"] = s41.wap(y.astype(float), new.astype(float))
    json.dump(res, open(OUT / "test.json", "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["select", "test"])
    {"select": select, "test": test}[ap.parse_args().stage]()
