"""
Daily scoring job: one day of Backblaze SMART data -> scores, tiers, daily alert queue with
urgency, root cause and action. This is what would run every night in deployment.

Features are built in DuckDB (minutes instead of the batch pipeline's hour) with exactly the batch
pipeline's rules: forward fill of SMART values within a drive and quarter, training medians for the
six core attributes, 7/14/30-day rolling mean and sample SD over (t - W days, t], day-over-day delta
against the drive's previous row, tenure/derived features. `--check` compares the day's scores with
the batch pipeline's scores for the same date (Q3 2026 evaluation) to prove the features match.

The model is the deployed one: the approved auto-retrained model if
results_autoretrain/deployed_model.json exists, otherwise the shipped model (threshold 0.73).

    python score_day.py --date 2026-09-30 [--check]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import time
from pathlib import Path

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb

RAW_ROOT = Path("data/raw")
FIRST_SEEN = Path("data/processed/fresh_q3_2026/first_seen.parquet")
OUT = Path("results_daily")
CACHE = Path("data/processed/daily_cache")
CORE = ["smart_5_raw", "smart_187_raw", "smart_188_raw", "smart_194_raw", "smart_197_raw", "smart_198_raw"]
WINDOWS = [7, 14, 30]
TOP_K = 2074
REF_ALERT = 0.0063935345308002685
TIERS = json.load(open("results_deploy2026/tier_cutoffs.json"))
FEATS = json.load(open("models/lgbm_feature_cols.json"))["feature_cols"]
SEEDS = json.load(open("models/lgbm_ensemble_seeds.json"))["seeds"]
MEDIANS = json.load(open("data/processed/features_by_batch/_train_medians.json"))
_spec = importlib.util.spec_from_file_location("mit", "12_mitigation_mapping.py")
MIT = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(MIT)


def deployed_model() -> dict:
    p = Path("results_autoretrain/deployed_model.json")
    if p.exists():
        d = json.loads(p.read_text())
        return {"name": "auto-retrained (approved " + d["approved_at"] + ")", "dir": d["model_dir"],
                "threshold": float(d["threshold"]), "high": float(d["threshold"])}
    return {"name": "shipped", "dir": "models_retrain2026/A", "threshold": 0.73, "high": TIERS["high_cutoff"]}


def daily_files() -> dict[pd.Timestamp, Path]:
    out = {}
    for p in RAW_ROOT.rglob("*.csv"):
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}\.csv", p.name) and "__MACOSX" not in p.parts:
            out[pd.Timestamp(p.stem)] = p
    return out


SMART = sorted({c for c in FEATS if c.startswith("smart_") and (c.endswith("_raw") or c.endswith("_normalized"))}
               | set(CORE) | {"smart_9_raw"})


def cached_day(d: pd.Timestamp, csv: Path) -> Path:
    """Each raw daily CSV is converted once to a small parquet with only the needed columns; in
    production this is the nightly ingest step, so a scoring run reads parquet, not 90 CSVs."""
    out = CACHE / f"{d.date()}.parquet"
    if out.exists():
        return out
    CACHE.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    have = {r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_csv('{csv.as_posix()}', all_varchar=true)").fetchall()}
    cols = ", ".join((f'TRY_CAST("{c}" AS DOUBLE)' if c in have else "CAST(NULL AS DOUBLE)") + f' AS "{c}"'
                     for c in SMART)
    tmp = out.with_suffix(".tmp")
    con.execute(f"""COPY (SELECT serial_number, model, CAST(date AS DATE) AS date, {cols}
                          FROM read_csv('{csv.as_posix()}', all_varchar=true)
                          QUALIFY row_number() OVER (PARTITION BY serial_number) = 1)
                    TO '{tmp.as_posix()}' (FORMAT parquet)""")
    tmp.replace(out)
    return out


def _q(d: pd.Timestamp) -> int:
    return d.year * 10 + d.quarter


def _advance(con: duckdb.DuckDBPyConnection, d: pd.Timestamp, path: str) -> None:
    """Fold one day's rows into the per-drive state (batch rules: SMART values carried forward within
    a drive and quarter; core attributes then filled with the training medians) and append that
    day's imputed core values to the 30-day history used by the rolling windows."""
    new_q = con.execute("SELECT count(*) = 0 OR max(q) <> ? FROM state", [_q(d)]).fetchone()[0]
    carry = (lambda c: "NULL") if new_q else (lambda c: f's."{c}"')
    cols = ", ".join(f'COALESCE(t."{c}", {carry(c)}) AS "{c}"' for c in SMART)
    # prev_* = imputed core values at the drive's previous reported day (for the day-over-day delta)
    prev = ", ".join(f'CASE WHEN t.serial_number IS NOT NULL THEN s."imp_{c}" ELSE s."prev_{c}" END AS "prev_{c}"'
                     for c in CORE)
    imp_cols = ", ".join(
        f'CASE WHEN t.serial_number IS NOT NULL THEN COALESCE(COALESCE(t."{c}", {carry(c)}), {float(MEDIANS[c])}) '
        f'ELSE s."imp_{c}" END AS "imp_{c}"' for c in CORE)
    con.execute(f"""
        CREATE OR REPLACE TABLE state AS
        SELECT COALESCE(t.serial_number, s.serial_number) AS serial_number,
               COALESCE(t.model, s.model) AS model, {_q(d)} AS q, {cols}, {imp_cols}, {prev},
               t.serial_number IS NOT NULL AS present,
               COALESCE(s.first_local, DATE '{d.date()}') AS first_local
        FROM state s FULL OUTER JOIN read_parquet('{path}') t USING (serial_number)""")
    con.execute(f"""INSERT INTO hist SELECT serial_number, DATE '{d.date()}', {", ".join(f'"imp_{c}"' for c in CORE)}
                    FROM state WHERE present""")
    con.execute(f"DELETE FROM hist WHERE date <= DATE '{d.date()}' - INTERVAL {max(WINDOWS)} DAY")


def build_features(day: pd.Timestamp, files: dict) -> pd.DataFrame:
    """Bootstrap the per-drive state from the start of the quarter (or 30 days back for the rolling
    windows, whichever is earlier) one day at a time, then read off the features for `day`. Each step
    only joins one day's rows (~370k drives) onto the state, so this takes minutes, not hours; a
    nightly deployment would keep the state and run a single step."""
    if day not in files:
        raise SystemExit(f"No raw file for {day.date()}")
    start = min(day.to_period("Q").start_time, day - pd.Timedelta(days=max(WINDOWS)))
    days = [d for d in sorted(files) if start <= d <= day]
    con = duckdb.connect()
    smart_def = ", ".join(f'"{c}" DOUBLE' for c in SMART)
    core_def = ", ".join(f'"imp_{c}" DOUBLE' for c in CORE)
    prev_def = ", ".join(f'"prev_{c}" DOUBLE' for c in CORE)
    con.execute(f"""CREATE TABLE state (serial_number VARCHAR, model VARCHAR, q INTEGER, {smart_def},
                    {core_def}, {prev_def}, present BOOLEAN, first_local DATE)""")
    con.execute(f"CREATE TABLE hist (serial_number VARCHAR, date DATE, {', '.join(f'{chr(34)}{c}{chr(34)} DOUBLE' for c in CORE)})")
    for i, d in enumerate(days):
        _advance(con, d, cached_day(d, files[d]).as_posix())
        if (i + 1) % 15 == 0 or d == day:
            print(f"  state through {d.date()} ({i + 1}/{len(days)} days)", flush=True)
    aggs = []
    for c in CORE:
        for w in WINDOWS:
            cond = f"date > DATE '{day.date()}' - INTERVAL {w} DAY"
            aggs.append(f'avg("{c}") FILTER (WHERE {cond}) AS "{c}_roll{w}_mean"')
            aggs.append(f'stddev_samp("{c}") FILTER (WHERE {cond}) AS "{c}_roll{w}_std"')
    noncore = ", ".join(f's."{c}"' for c in SMART if c not in CORE)
    core_now = ", ".join(f's."imp_{c}" AS "{c}"' for c in CORE)
    delta = ", ".join(f'COALESCE(s."imp_{c}" - s."prev_{c}", 0.0) AS "{c}_delta"' for c in CORE)
    df = con.execute(f"""
        WITH roll AS (SELECT serial_number, {", ".join(aggs)} FROM hist GROUP BY serial_number),
             fs AS (SELECT serial_number, CAST(first_date AS DATE) AS first_date
                    FROM read_parquet('{FIRST_SEEN.as_posix()}'))
        SELECT s.serial_number, s.model, {noncore}, {core_now}, {delta}, r.* EXCLUDE (serial_number),
               date_diff('day', COALESCE(fs.first_date, s.first_local), DATE '{day.date()}') AS days_since_install
        FROM state s JOIN roll r USING (serial_number) LEFT JOIN fs USING (serial_number)
        WHERE s.present""").df()
    df["power_on_years"] = df["smart_9_raw"] / 8760.0
    df["error_total"] = df[["smart_187_raw", "smart_197_raw", "smart_198_raw"]].sum(axis=1)
    df["temp_stress"] = (df["smart_194_raw"] - 30.0).clip(lower=0)
    return df


def explain(boosters, X: np.ndarray) -> list[dict]:
    contrib = np.mean([b.predict(X, pred_contrib=True) for b in boosters], axis=0)[:, :-1]
    out = []
    for row in contrib:
        i = int(np.argmax(row))
        feat = FEATS[i]
        entry = MIT.lookup_entry(MIT.strip_suffix(feat))
        out.append({"top_driver": feat, "shap": float(row[i]),
                    "direction": "increased risk" if row[i] > 0 else "decreased risk",
                    "root_cause": entry["root_cause"], "action": entry["action"]})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    day = pd.Timestamp(args.date)
    t0 = time.time()
    model = deployed_model()
    df = build_features(day, daily_files())
    t_feat = time.time() - t0
    boosters = [lgb.Booster(model_file=f"{model['dir']}/lgbm_model_seed{s}.txt") for s in SEEDS]
    X = df[FEATS].astype("float32").to_numpy()
    df["score"] = np.mean([b.predict(X, num_threads=0) for b in boosters], axis=0)
    df["tier"] = np.where(df["score"] >= model["high"], "HIGH",
                          np.where(df["score"] >= TIERS["medium_cutoff"], "MEDIUM", "LOW"))
    q = df.nlargest(TOP_K, "score").reset_index(drop=True)
    Xq = q[FEATS].astype("float32").to_numpy()
    aft = xgb.Booster(model_file="models/urgency/pa_xgb_aft.json")
    pred = np.clip(aft.inplace_predict(Xq) - 1.0, 0.0, None)
    ref = np.sort(pd.read_csv("models/urgency/pa_xgb_aft_val_preds.csv")["aft_rul_pred"].to_numpy())
    q["urgency_pct"] = 100.0 * (1.0 - np.searchsorted(ref, pred, side="right") / len(ref))
    q = pd.concat([q, pd.DataFrame(explain(boosters, Xq))], axis=1)
    q.insert(0, "rank", np.arange(1, len(q) + 1))
    cols = ["rank", "serial_number", "model", "score", "tier", "urgency_pct", "top_driver", "direction",
            "root_cause", "action"]
    out = OUT / str(day.date())
    out.mkdir(parents=True, exist_ok=True)
    q[cols].to_csv(out / "queue.csv", index=False)
    alerts = int((df["score"] >= model["threshold"]).sum())
    summary = {"date": str(day.date()), "model": model["name"], "drives_scored": int(len(df)),
               "tiers": df["tier"].value_counts().reindex(["HIGH", "MEDIUM", "LOW"], fill_value=0).astype(int).to_dict(),
               "alerts_at_threshold": alerts, "alert_threshold": model["threshold"],
               "alert_ratio_vs_plan": alerts / len(df) / REF_ALERT, "queue_size": int(len(q)),
               "feature_seconds": round(t_feat, 1), "total_seconds": round(time.time() - t0, 1)}
    if args.check:
        ref_scores = duckdb.sql(
            "SELECT serial_number, p_A FROM read_parquet('data/processed/fresh_q3_2026/scores/*.parquet') "
            f"WHERE CAST(date AS DATE) = DATE '{day.date()}'").df()
        m = df[["serial_number", "score"]].merge(ref_scores, on="serial_number", how="inner")
        diff = np.abs(m["score"] - m["p_A"])
        tier = lambda s: np.where(s >= TIERS["high_cutoff"], 2, np.where(s >= TIERS["medium_cutoff"], 1, 0))
        summary["check"] = {"reference": "batch pipeline (44_fresh_q3_2026.py), shipped model",
                            "matched_drives": int(len(m)), "drives_today": int(len(df)),
                            "max_abs_score_diff": float(diff.max()),
                            "share_diff_over_1e-4": float((diff > 1e-4).mean()),
                            "same_alert_at_0.73": float(((m["score"] >= 0.73) == (m["p_A"] >= 0.73)).mean()),
                            "alerts_daily_vs_batch": [int((m["score"] >= 0.73).sum()), int((m["p_A"] >= 0.73).sum())],
                            "same_tier": float((tier(m["score"]) == tier(m["p_A"])).mean()),
                            "queue_overlap_top_k": float(len(set(m.nlargest(TOP_K, "score")["serial_number"])
                                                             & set(m.nlargest(TOP_K, "p_A")["serial_number"])) / TOP_K)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    (OUT / "latest.json").write_text(json.dumps({"date": str(day.date())}))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
