"""Per-manufacturer test performance (Jan-Jun 2026, real rate), shipped scores. Exploratory."""
import sys, json
import duckdb, numpy as np, pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
sys.stdout.reconfigure(encoding="utf-8")
OUT = sys.argv[1]
con = duckdb.connect(); con.execute("SET memory_limit='6GB'; SET threads=4")
df = con.execute("""
WITH f AS (SELECT serial_number, CAST(date AS DATE) d, model FROM read_parquet('data/processed/fresh2026/features/*.parquet')
           WHERE CAST(date AS DATE) <= DATE '2026-06-16'),
     s AS (SELECT serial_number, date d, p, y FROM read_parquet('results_deploy2026/_work/scores/*.parquet')
           WHERE date <= DATE '2026-06-16')
SELECT s.serial_number, s.d, s.p, s.y,
  CASE WHEN f.model LIKE 'ST%' THEN 'Seagate' WHEN f.model LIKE 'WDC%' OR f.model LIKE 'WU%' OR f.model LIKE 'WD%' THEN 'Western Digital'
       WHEN f.model LIKE 'TOSHIBA%' OR f.model LIKE 'MG%' THEN 'Toshiba' WHEN f.model LIKE 'HGST%' OR f.model LIKE 'HU%' THEN 'HGST'
       ELSE 'Other (boot SSDs)' END maker
FROM s JOIN f USING (serial_number, d) ORDER BY s.serial_number, s.d""").fetchdf()
print("rows", len(df), "pos", int(df.y.sum()))
rng = np.random.default_rng(20261210)
def wap(p_sorted_y, w):  # weighted AP on rows pre-sorted by descending score
    tp = np.cumsum(w * p_sorted_y); allw = np.cumsum(w)
    prec = np.divide(tp, allw, out=np.zeros_like(tp), where=allw > 0)
    return float((w * p_sorted_y * prec).sum() / (w * p_sorted_y).sum())
rows = []
for maker, g in df.groupby("maker"):
    y = g.y.to_numpy(); p = g.p.to_numpy()
    if y.sum() == 0:
        rows.append({"maker": maker, "drives": g.serial_number.nunique(), "drive_days": len(g), "failing_drives": 0}); continue
    codes, uniq = pd.factorize(g.serial_number)
    order = np.argsort(-p, kind="stable"); ys = y[order].astype(float); cs = codes[order]
    ap = average_precision_score(y, p); prev = y.mean()
    boots = []
    for _ in range(500):
        cnt = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq)).astype(float)
        boots.append(wap(ys, cnt[cs]))
    last = g.groupby("serial_number").tail(1).set_index("serial_number")["p"]
    ever = g.groupby("serial_number")["y"].max()
    pred = p >= 0.73
    rows.append({"maker": maker, "drives": len(uniq), "drive_days": len(g), "failing_drives": int(ever.sum()),
                 "prevalence_pct": prev * 100, "auprc": ap, "auprc_lo": np.percentile(boots, 2.5),
                 "auprc_hi": np.percentile(boots, 97.5), "lift": ap / prev,
                 "drive_roc_auc": roc_auc_score(ever.to_numpy(), last.reindex(ever.index).to_numpy()),
                 "precision_at_073": (pred & (y == 1)).sum() / pred.sum(), "recall_at_073": (pred & (y == 1)).sum() / y.sum()})
    print(rows[-1], flush=True)
res = pd.DataFrame(rows); res.to_csv(OUT, index=False); print(res.round(4).to_string())
