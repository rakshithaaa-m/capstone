"""Evaluation-shortcut audit (pre-registered: results_shortcuts/PREREGISTRATION_shortcut_audit.md).

How much does each common evaluation shortcut, applied alone to the honest protocol,
change the reported numbers for Model 2 on the 2026 test period?  And stacked?

    python 38_shortcut_audit.py export     # shipped scores + alternative labels -> _work/rows.parquet
    python 38_shortcut_audit.py rescore    # R0, S1-S5 on the shipped scores (no training)
    python 38_shortcut_audit.py split      # S6: random-row vs by-drive split, one booster each
    python 38_shortcut_audit.py stacked    # S-all: S6-random + S4 label + 1:1 test + tuned threshold
    python 38_shortcut_audit.py boot       # drive-clustered AUPRC CIs (B = 200)
    python 38_shortcut_audit.py table      # results_shortcuts/shortcuts.csv
    python 38_shortcut_audit.py all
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
from sklearn.metrics import average_precision_score

OUT = Path("results_shortcuts")
WORK = OUT / "_work"
SCORES = "results_deploy2026/_work/scores/*.parquet"
FEATURES = Path("data/processed/fresh2026/features")
TEST_END = "2026-06-16"
SEED = 20261107
REPS = 10
NEG_PER_POS = 10          # Model 2's training ratio (3,882,979 : 388,417)
BOOT = 200
MARGIN = 0.003


def _load(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


S27 = _load("s27", "27_prevalence_inflation.py")
THR = float(json.load(open("results_retrain2026/results.json"))["fitted_on_validation"]["A"]["threshold"])
FEATS = json.load(open("models_retrain2026/A/config.json"))["feature_cols"]


def _duck() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute("SET memory_limit='5GB'; SET threads=4; SET preserve_insertion_order=false")
    con.execute(f"SET temp_directory='{(Path.home() / 'duck_spool').as_posix()}'")
    return con


def _save(name: str, obj) -> None:
    OUT.mkdir(exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(obj, indent=2, default=float))
    print(f"[{name.upper()}] saved", flush=True)


def _read(path: Path, label: str = "y"):
    t = pq.read_table(path, columns=["drive_id", "prob", label])
    return t["drive_id"].to_numpy(), t["prob"].to_numpy(), t[label].to_numpy().astype(np.int8)


# ------------------------------------------------------------------ export
def export() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    con = _duck()
    con.execute(f"""COPY (
        WITH s AS (SELECT serial_number, CAST(date AS DATE) d, p, y FROM read_parquet('{SCORES}')
                   WHERE date <= DATE '{TEST_END}'),
             f AS (SELECT serial_number, CAST(date AS DATE) d, rul_days, failure
                   FROM read_parquet('{FEATURES.as_posix()}/*.parquet') WHERE CAST(date AS DATE) <= DATE '{TEST_END}')
        SELECT CAST(dense_rank() OVER (ORDER BY s.serial_number) - 1 AS INTEGER) AS drive_id,
               CAST(s.p AS FLOAT) AS prob, CAST(s.y AS TINYINT) AS y,
               CAST(coalesce(f.rul_days BETWEEN 0 AND 14, false) AS TINYINT) AS y04,
               CAST(coalesce(f.failure = 1, false) AS TINYINT) AS y0
        FROM s LEFT JOIN f USING (serial_number, d))
        TO '{(WORK / 'rows.parquet').as_posix()}' (FORMAT parquet)""")
    n, a, b, c = con.execute(f"SELECT count(*), sum(y), sum(y04), sum(y0) FROM '{(WORK / 'rows.parquet').as_posix()}'").fetchone()
    print(f"[EXPORT] {n:,} rows; positives y {a:,}, y04 {b:,}, y0 {c:,}", flush=True)


# ----------------------------------------------------------------- rescore
def _undersample(prob, y, ratio, rng):
    n_pos, n_neg = int(y.sum()), int(len(y) - y.sum())
    keep = (y == 1) | (rng.random(len(y), dtype=np.float32) < ratio * n_pos / n_neg)
    return S27.metrics(prob[keep], y[keep], THR)


def rescore() -> None:
    drive, prob, y = _read(WORK / "rows.parquet")
    t = pq.read_table(WORK / "rows.parquet", columns=["y04", "y0"])
    y04, y0 = t["y04"].to_numpy().astype(np.int8), t["y0"].to_numpy().astype(np.int8)
    del t
    res = {"threshold": THR}
    res["R0"] = S27.metrics(prob, y, THR)
    print(f"[R0] {res['R0']}", flush=True)
    rng = np.random.default_rng(SEED)
    for ratio in (100, 10, 1):
        reps = [_undersample(prob, y, ratio, rng) for _ in range(REPS)]
        res[f"S1_1to{ratio}"] = {k: float(np.mean([r[k] for r in reps])) for k in reps[0]} | {
            "auprc_min": min(r["auprc"] for r in reps), "auprc_max": max(r["auprc"] for r in reps)}
        print(f"[S1 1:{ratio}] AUPRC {res[f'S1_1to{ratio}']['auprc']:.4f}", flush=True)
    failing = np.zeros(int(drive.max()) + 1, dtype=bool)
    failing[drive[y == 1]] = True
    keep = (y == 1) | ~failing[drive]
    res["S2"] = S27.metrics(prob[keep], y[keep], THR)
    del keep, failing
    # S3: the R0 metrics already carry best F1 over all test thresholds
    res["S3"] = {"f1_at_validation_threshold": res["R0"]["f1_at_thr"], "best_f1_tuned_on_test": res["R0"]["best_f1"]}
    res["S4"] = S27.metrics(prob, y04, THR)
    res["S5"] = S27.metrics(prob, y0, THR)
    for k in ("S2", "S4", "S5"):
        print(f"[{k}] AUPRC {res[k]['auprc']:.4f}  ROC {res[k]['roc_auc']:.4f}  P {res[k]['precision_at_thr']:.4f}", flush=True)
    _save("rescore", res)


# ------------------------------------------------------------------- split
def _parts():
    return sorted(FEATURES.glob("part_*.parquet"))


def _flags_sql(path: Path, cols: str, where: str = "") -> str:
    return f"""SELECT {cols}, serial_number, failure_within_14d AS y,
                      CAST(coalesce(rul_days BETWEEN 0 AND 14, false) AS TINYINT) AS y04,
                      hash(serial_number || '|' || CAST(CAST(date AS DATE) AS VARCHAR)) % 10 AS h_row,
                      hash(serial_number) % 10 AS h_drive,
                      hash(serial_number || '|' || CAST(CAST(date AS DATE) AS VARCHAR) || '|neg') % 1000000 AS h_neg
               FROM read_parquet('{path.as_posix()}') WHERE CAST(date AS DATE) <= DATE '{TEST_END}' {where}"""


def split() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    con = _duck()
    cols = ", ".join(f'"{c}"' for c in FEATS)
    files = ", ".join(f"'{p.as_posix()}'" for p in _parts())
    src = _flags_sql(Path("x"), cols).replace("read_parquet('x')", f"read_parquet([{files}])")
    params = json.load(open("models/lgbm_best_params.json"))
    n_trees = params.pop("n_estimators")
    lgb_params = {"objective": "binary", "verbosity": -1, "seed": 42, "bagging_seed": 42,
                  "feature_fraction_seed": 42, "bagging_freq": 1, "num_threads": 4,
                  "learning_rate": params["learning_rate"], "num_leaves": params["num_leaves"],
                  "max_depth": params["max_depth"], "min_child_samples": params["min_child_samples"],
                  "bagging_fraction": params["subsample"], "feature_fraction": params["colsample_bytree"],
                  "lambda_l1": params["reg_alpha"], "lambda_l2": params["reg_lambda"]}
    info = {}
    boosters = {}
    for arm, key in (("random", "h_row"), ("drive", "h_drive")):
        path = WORK / f"s6_{arm}_train.parquet"
        if not path.exists():
            n_pos, n_neg = con.execute(f"SELECT sum(y), count(*) - sum(y) FROM ({src}) WHERE {key} < 7").fetchone()
            rate = NEG_PER_POS * n_pos / n_neg
            con.execute(f"""COPY (SELECT * FROM ({src}) WHERE {key} < 7
                                  AND (y = 1 OR h_neg < {int(rate * 1e6)}))
                            TO '{path.as_posix()}' (FORMAT parquet)""")
        tr = pd.read_parquet(path, columns=FEATS + ["y"])
        info[arm] = {"train_rows": len(tr), "train_pos": int(tr["y"].sum())}
        print(f"[S6 {arm}] training on {len(tr):,} rows, {int(tr['y'].sum()):,} positives", flush=True)
        t0 = time.time()
        boosters[arm] = lgb.train(lgb_params, lgb.Dataset(tr[FEATS].astype("float32"), label=tr["y"]),
                                  num_boost_round=n_trees)
        boosters[arm].save_model(str(WORK / f"s6_{arm}.txt"))
        info[arm]["train_minutes"] = (time.time() - t0) / 60
        del tr
    # score each arm's test part, streaming one parquet part at a time
    out = {arm: [] for arm in boosters}
    t0 = time.time()
    for i, f in enumerate(_parts()):
        df = con.execute(_flags_sql(f, cols)).fetchdf()
        X = df[FEATS].astype("float32").to_numpy()
        for arm, key in (("random", "h_row"), ("drive", "h_drive")):
            m = (df[key] >= 7).to_numpy()
            if m.any():
                out[arm].append(pd.DataFrame({"serial_number": df["serial_number"].to_numpy()[m],
                                              "prob": boosters[arm].predict(X[m], num_threads=4).astype("float32"),
                                              "y": df["y"].to_numpy()[m].astype("int8"),
                                              "y04": df["y04"].to_numpy()[m].astype("int8")}))
        print(f"[S6] scored part {i + 1}/{len(_parts())}  {(time.time() - t0) / 60:.1f} min", flush=True)
    for arm, frames in out.items():
        d = pd.concat(frames, ignore_index=True)
        d.insert(0, "drive_id", pd.factorize(d.pop("serial_number"))[0].astype("int32"))
        d.to_parquet(WORK / f"s6_{arm}_test.parquet", index=False)
        info[arm].update(S27.metrics(d["prob"].to_numpy(), d["y"].to_numpy(), THR))
        info[arm]["test_drives"] = int(d["drive_id"].max()) + 1
        print(f"[S6 {arm}] test {len(d):,} rows, AUPRC {info[arm]['auprc']:.4f}", flush=True)
    _save("split", info)


# ----------------------------------------------------------------- stacked
def stacked() -> None:
    _, prob, y04 = _read(WORK / "s6_random_test.parquet", "y04")
    rng = np.random.default_rng(SEED)
    reps = [_undersample(prob, y04, 1, rng) for _ in range(REPS)]
    res = {k: float(np.mean([r[k] for r in reps])) for k in reps[0]}
    res.update({"auprc_min": min(r["auprc"] for r in reps), "auprc_max": max(r["auprc"] for r in reps),
                "note": "S6-random scores, label 0-14 days, 1:1 test, best F1 tuned on the sample"})
    print(f"[S-all] AUPRC {res['auprc']:.4f}  ROC {res['roc_auc']:.4f}  bestF1 {res['best_f1']:.4f}  "
          f"P@thr {res['precision_at_thr']:.4f}", flush=True)
    _save("stacked", res)


# -------------------------------------------------------------------- boot
def _boot_ci(drive, prob, y, s17) -> tuple[float, float, float]:
    order = np.argsort(-prob, kind="stable")
    ys, ss, ds = y[order], prob[order], drive[order]
    del order
    n = int(ds.max()) + 1
    rng = np.random.default_rng(SEED)
    reps = np.empty(BOOT)
    for b in range(BOOT):
        reps[b] = s17.weighted_ap(ys, ss, ds, np.bincount(rng.integers(0, n, n), minlength=n).astype(np.int32))
    lo, hi = np.percentile(reps, [2.5, 97.5])
    return float(average_precision_score(y, prob)), float(lo), float(hi)


def boot() -> None:
    s17 = _load("s17", "17_ablation_compare.py")
    jobs = {"R0": (WORK / "rows.parquet", "y"), "S4": (WORK / "rows.parquet", "y04"),
            "S5": (WORK / "rows.parquet", "y0"), "S6_random": (WORK / "s6_random_test.parquet", "y"),
            "S6_drive": (WORK / "s6_drive_test.parquet", "y")}
    path = OUT / "boot.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    for name, (p, label) in jobs.items():
        if name in res:
            continue
        t0 = time.time()
        point, lo, hi = _boot_ci(*_read(p, label), s17)
        res[name] = {"auprc": point, "ci_lo": lo, "ci_hi": hi, "boot": BOOT}
        path.write_text(json.dumps(res, indent=2))
        print(f"[BOOT {name}] {point:.5f} [{lo:.5f}, {hi:.5f}]  {(time.time() - t0) / 60:.1f} min", flush=True)


# ------------------------------------------------------------------- table
def table() -> None:
    r = json.loads((OUT / "rescore.json").read_text())
    s6 = json.loads((OUT / "split.json").read_text())
    st = json.loads((OUT / "stacked.json").read_text())
    ci = json.loads((OUT / "boot.json").read_text())
    infra = json.load(open("results_model2/infra_ablation.json"))
    r0 = r["R0"]
    rows = []

    def add(sid, name, m, ci_key=None, note=""):
        c = ci.get(ci_key, {}) if ci_key else {}
        rows.append({"id": sid, "protocol": name, "auprc": m.get("auprc"), "auprc_ci_lo": c.get("ci_lo"),
                     "auprc_ci_hi": c.get("ci_hi"), "roc_auc": m.get("roc_auc"),
                     "precision_at_thr": m.get("precision_at_thr"), "recall_at_thr": m.get("recall_at_thr"),
                     "best_f1": m.get("best_f1"),
                     "auprc_x_R0": (m["auprc"] / r0["auprc"]) if m.get("auprc") is not None else None, "note": note})

    add("R0", "honest: temporal test, real prevalence, validation threshold", r0, "R0")
    for k in (100, 10, 1):
        add("S1", f"balanced test set 1:{k}", r[f"S1_1to{k}"], note=f"mean of {REPS} reps")
    add("S2", "failed-vs-healthy negatives", r["S2"])
    add("S3", "threshold tuned on test (best F1)", {"auprc": r0["auprc"], "best_f1": r0["best_f1"]},
        note=f"F1 {r0['f1_at_thr']:.4f} at the validation threshold -> {r0['best_f1']:.4f} tuned on test")
    add("S4", "failure day counted as positive (0-14 d)", r["S4"], "S4")
    add("S5", "same-day detection (failure row)", r["S5"], "S5")
    add("S6", "random row split (same period)", s6["random"], "S6_random")
    add("S6c", "control: split by drive (same period)", s6["drive"], "S6_drive")
    add("S7", "operator identifiers as features", {"auprc": infra["auprc_B_with_infra"]},
        note=f"from results_model2/infra_ablation.json; paired delta CI {infra['ci']}")
    add("S-all", "S6 + S4 + 1:1 test + threshold tuned", st, note=st["note"])
    df = pd.DataFrame(rows)

    def verdict(row):
        c = ci.get({"S4": "S4", "S5": "S5", "S6": "S6_random"}.get(row["id"], ""), {})
        if row["id"] in ("R0", "S6c", "S3") or row["auprc"] is None:
            return ""
        diff = abs(row["auprc"] - r0["auprc"]) > MARGIN
        if c:
            excl = not (c["ci_lo"] <= r0["auprc"] <= c["ci_hi"])
            return "material" if diff and excl else "not material"
        return "material" if diff else "not material"
    df["verdict"] = df.apply(verdict, axis=1)
    rnd, drv = ci["S6_random"], ci["S6_drive"]
    leak = ("material" if rnd["ci_lo"] > drv["ci_hi"]
            else "absent" if (rnd["ci_lo"] <= drv["ci_hi"] and drv["ci_lo"] <= rnd["ci_hi"]
                              and abs(rnd["auprc"] - drv["auprc"]) < MARGIN) else "inconclusive")
    df.to_csv(OUT / "shortcuts.csv", index=False)
    _save("verdict", {"s6_leakage": leak, "s6_delta": rnd["auprc"] - drv["auprc"]})
    pd.set_option("display.width", 220)
    print(df.drop(columns=["note"]).to_string(index=False))
    print(f"[S6] leakage inflation {rnd['auprc'] - drv['auprc']:+.4f}: {leak}")


STAGES = {"export": export, "rescore": rescore, "split": split, "stacked": stacked, "boot": boot, "table": table}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=list(STAGES) + ["all"])
    args = ap.parse_args()
    for name in (STAGES if args.stage == "all" else [args.stage]):
        t0 = time.time()
        STAGES[name]()
        print(f"[DONE] {name} ({(time.time() - t0) / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
