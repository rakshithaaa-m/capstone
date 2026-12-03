"""
Stage 43 -- automatic retraining with a quality gate and human approval
(pre-registered: results_autoretrain/PREREGISTRATION.md).

    python 43_auto_retrain.py run        # trigger -> data -> train -> recalibrate -> gate -> request
    python 43_auto_retrain.py approve    # operator approval: marks the challenger as deployed
    python 43_auto_retrain.py replay     # 2026-05-01..06-16: champion vs challenger (used once)
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import time
from datetime import datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

TARGET = "failure_within_14d"
LABEL_LAG = 14
GATE_MARGIN = 0.003
SEED = 42
BATCH = 500_000
PROCESSED = Path("data/processed")
SAMPLE_A = PROCESSED / "retrain2026" / "train_resampled_A.parquet"
OLD_TEST = PROCESSED / "features_test.parquet"
FRESH = PROCESSED / "fresh2026" / "features"
PREDS_A = PROCESSED / "retrain2026" / "preds_test_A.parquet"
WORK = PROCESSED / "autoretrain"
MODELS = Path("models_autoretrain")
OUT = Path("results_autoretrain")
DRIFT = Path("results_deploy2026/drift.json")
KEEP_PROB = 0.006305           # Stage 29's 1:10 negative keep probability
CHAMPION_THR = 0.73
_s = importlib.util.spec_from_file_location("s41", "41_improve_study.py")
s41 = importlib.util.module_from_spec(_s)
_s.loader.exec_module(s41)


def feats() -> list[str]:
    return json.load(open("models/lgbm_feature_cols.json"))["feature_cols"]


def seeds() -> list[int]:
    return json.load(open("models/lgbm_ensemble_seeds.json"))["seeds"]


def windows() -> dict:
    d = json.load(open(DRIFT))["deployed"]
    month = pd.Timestamp(d["first_retrain"] + "-01")
    trigger = month + pd.offsets.MonthBegin(1)
    last_lab = trigger - pd.Timedelta(days=LABEL_LAG + 1)
    gate_start = last_lab - pd.Timedelta(days=16)
    train_end = gate_start - pd.Timedelta(days=LABEL_LAG + 1)
    return {"retrain_month": d["first_retrain"], "trigger": trigger, "last_labelled": last_lab,
            "gate": (gate_start, last_lab), "train_end": train_end,
            "reference_alert_rate": d["reference_alert_rate"]}


def iter_rows(lo: pd.Timestamp, hi: pd.Timestamp, cols: list[str]):
    """Rows with lo <= date <= hi from the 2025 H2 file and the 2026 feature parts."""
    srcs = []
    if lo <= pd.Timestamp("2025-12-17"):
        srcs.append(("old", OLD_TEST))
    if hi >= pd.Timestamp("2026-01-01"):
        srcs += [("new", p) for p in sorted(FRESH.glob("part_*.parquet"))]
    for kind, path in srcs:
        cap = min(hi, pd.Timestamp("2025-12-17")) if kind == "old" else hi
        for b in pq.ParquetFile(path).iter_batches(batch_size=BATCH, columns=cols):
            df = b.to_pandas()
            df["date"] = pd.to_datetime(df["date"])
            df = df[(df["date"] >= lo) & (df["date"] <= cap)]
            if len(df):
                yield df


def ensemble_predict(boosters, X):
    return np.mean([b.predict(X, num_threads=0) for b in boosters], axis=0)


def run() -> None:
    OUT.mkdir(exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    w = windows()
    f = feats()
    log = {"started": datetime.now().isoformat(timespec="seconds"),
           **{k: (str(v.date()) if isinstance(v, pd.Timestamp) else v) for k, v in w.items() if k != "gate"},
           "gate": [str(w["gate"][0].date()), str(w["gate"][1].date())]}
    print(f"[TRIGGER] RETRAIN in {w['retrain_month']} -> job on {w['trigger'].date()}; "
          f"train to {w['train_end'].date()}, gate {w['gate'][0].date()}..{w['gate'][1].date()}", flush=True)

    # 1) training data: shipped sample + 1:10 of the newly labelled rows
    new_path = WORK / "new_rows.parquet"
    if not new_path.exists():
        rng = np.random.default_rng(SEED + 43)
        parts = []
        for df in iter_rows(pd.Timestamp("2025-06-17"), w["train_end"], ["date", TARGET] + f):
            y = df[TARGET].to_numpy()
            parts.append(df[(y == 1) | (rng.random(len(df)) < KEEP_PROB)])
        pd.concat(parts, ignore_index=True).to_parquet(new_path, index=False)
    old = pd.read_parquet(SAMPLE_A, columns=[TARGET] + f)
    new = pd.read_parquet(new_path, columns=[TARGET] + f)
    X = np.vstack([old[f].astype("float32").to_numpy(), new[f].astype("float32").to_numpy()])
    y = np.r_[old[TARGET].to_numpy(), new[TARGET].to_numpy()].astype(int)
    log.update({"train_rows": int(len(y)), "train_pos": int(y.sum()), "new_rows": int(len(new)),
                "new_pos": int(new[TARGET].sum())})
    del old, new
    print(f"[DATA] {len(y):,} rows ({int(y.sum()):,} positives), {log['new_rows']:,} new", flush=True)

    # 2) train with the shipped recipe
    params = json.load(open("models/lgbm_best_params.json"))
    MODELS.mkdir(exist_ok=True)
    for s in seeds():
        path = MODELS / f"lgbm_model_seed{s}.txt"
        if path.exists():
            continue
        t0 = time.time()
        m = lgb.LGBMClassifier(**params, objective="binary", verbosity=-1, random_state=s)
        m.fit(X, y)
        m.booster_.save_model(str(path))
        print(f"[TRAIN] seed {s} in {(time.time() - t0) / 60:.1f} min", flush=True)
    del X, y
    chall = [lgb.Booster(model_file=str(MODELS / f"lgbm_model_seed{s}.txt")) for s in seeds()]
    champ = [lgb.Booster(model_file=f"models_retrain2026/A/lgbm_model_seed{s}.txt") for s in seeds()]

    # 3) gate window scores, recalibration, gate
    ys, pc, pn = [], [], []
    for df in iter_rows(*w["gate"], ["date", TARGET] + f):
        X = df[f].astype("float32").to_numpy()
        ys.append(df[TARGET].to_numpy().astype(float))
        pc.append(ensemble_predict(champ, X))
        pn.append(ensemble_predict(chall, X))
    ys, pc, pn = np.concatenate(ys), np.concatenate(pc), np.concatenate(pn)
    thr = float(np.quantile(pn, 1 - w["reference_alert_rate"]))
    ap_c, ap_n = s41.wap(ys, pc), s41.wap(ys, pn)
    passed = ap_n >= ap_c - GATE_MARGIN
    log.update({"gate_rows": int(len(ys)), "gate_pos": int(ys.sum()), "gate_auprc_champion": ap_c,
                "gate_auprc_challenger": ap_n, "gate_alert_ratio_champion":
                float(np.mean(pc >= CHAMPION_THR) / w["reference_alert_rate"]),
                "challenger_threshold": thr, "gate_margin": GATE_MARGIN,
                "status": "PROMOTE_PENDING_APPROVAL" if passed else "REJECTED_KEEP_CHAMPION",
                "finished": datetime.now().isoformat(timespec="seconds")})
    json.dump(log, open(OUT / "promotion_request.json", "w"), indent=2)
    print(json.dumps(log, indent=2), flush=True)


def approve() -> None:
    req = json.load(open(OUT / "promotion_request.json"))
    if req["status"] != "PROMOTE_PENDING_APPROVAL":
        print(f"[APPROVE] nothing to approve: {req['status']}")
        return
    req["status"] = "APPROVED_DEPLOYED"
    req["approved_at"] = datetime.now().isoformat(timespec="seconds")
    json.dump(req, open(OUT / "promotion_request.json", "w"), indent=2)
    json.dump({"model_dir": str(MODELS), "threshold": req["challenger_threshold"],
               "approved_at": req["approved_at"]}, open(OUT / "deployed_model.json", "w"), indent=2)
    print(f"[APPROVE] challenger deployed with threshold {req['challenger_threshold']:.4f}")


def replay() -> None:
    w = windows()
    req = json.load(open(OUT / "promotion_request.json"))
    f = feats()
    chall = [lgb.Booster(model_file=str(MODELS / f"lgbm_model_seed{s}.txt")) for s in seeds()]
    lo, hi = w["trigger"], pd.Timestamp("2026-06-16")
    parts, t0 = [], time.time()
    for df in iter_rows(lo, hi, ["serial_number", "date", TARGET] + f):
        parts.append(pd.DataFrame({"serial_number": df["serial_number"].to_numpy(),
                                   "date": df["date"].to_numpy(),
                                   "p_new": ensemble_predict(chall, df[f].astype("float32").to_numpy())}))
    s = pd.concat(parts, ignore_index=True)
    print(f"[REPLAY] scored {len(s):,} rows ({(time.time() - t0) / 60:.1f} min)", flush=True)
    a = pd.read_parquet(PREDS_A, columns=["serial_number", "date", "y", "p_A"])
    a["date"] = pd.to_datetime(a["date"])
    a = a[(a["date"] >= lo) & (a["date"] <= hi)]
    df = a.merge(s, on=["serial_number", "date"], how="inner", validate="one_to_one")
    y = df["y"].to_numpy().astype(float)
    pa_, pn = df["p_A"].to_numpy(), df["p_new"].to_numpy()
    ref, thr = w["reference_alert_rate"], req["challenger_threshold"]

    def at(p, t):
        al = p >= t
        tp = float((al & (y == 1)).sum())
        return {"alert_ratio": float(al.mean() / ref), "precision": tp / max(al.sum(), 1), "recall": tp / y.sum()}

    codes, uniq = pd.factorize(df["serial_number"])
    oa, la = s41_prepare(pa_)
    on, ln = s41_prepare(pn)
    one = np.ones(len(y))
    res = {"window": [str(lo.date()), str(hi.date())], "rows": int(len(y)), "positives": int(y.sum()),
           "auprc_champion": ap(oa, la, y, one), "auprc_challenger": ap(on, ln, y, one),
           "champion_at_0.73": at(pa_, CHAMPION_THR), "challenger_at_recalibrated": at(pn, thr),
           "challenger_threshold": thr}
    rng = np.random.default_rng(SEED)
    diffs = []
    for _ in range(200):
        wts = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))[codes].astype(float)
        diffs.append(ap(on, ln, y, wts) - ap(oa, la, y, wts))
    res["auprc_diff"] = res["auprc_challenger"] - res["auprc_champion"]
    res["auprc_diff_ci95"] = [float(x) for x in np.percentile(diffs, [2.5, 97.5])]
    json.dump(res, open(OUT / "replay.json", "w"), indent=2)
    print(json.dumps(res, indent=2))


def s41_prepare(p):
    o = np.argsort(-p, kind="mergesort")
    return o, np.r_[np.nonzero(np.diff(p[o]))[0], len(p) - 1]


def ap(o, last, y, w) -> float:
    ws, ys = w[o], y[o]
    tp, fp = np.cumsum(ws * ys)[last], np.cumsum(ws * (1 - ys))[last]
    prec, rec = tp / np.maximum(tp + fp, 1e-300), tp / tp[-1]
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("stage", choices=["run", "approve", "replay"])
    {"run": run, "approve": approve, "replay": replay}[a.parse_args().stage]()
