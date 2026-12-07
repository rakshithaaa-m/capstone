"""Sanity checks on the base-paper rows (run after fit; exploratory, not part of the pre-registered gate)."""
import json
import sys

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
df = pd.read_parquet("data/processed/basepaper/rows.parquet")
d = df[df["model"] == "ST4000DM000"]
print("rows per drive:", d.groupby("serial_number").size().describe().round(1).to_dict())
print("rul range:", int(d.rul_days.min()), int(d.rul_days.max()))
feats = json.load(open("models/lgbm_feature_cols.json"))["feature_cols"]
corr = {}
for c in feats:
    x = d[c]
    if x.nunique() > 1:
        corr[c] = d["rul_days"].corr(x, method="spearman")
s = pd.Series(corr).dropna().sort_values(key=np.abs, ascending=False)
print("\nstrongest Spearman |rho| with RUL (pooled):")
print(s.head(12).round(3).to_string())
# within-drive change: does a core counter actually move during the 60 days?
for c in ["smart_5_raw", "smart_187_raw", "smart_197_raw", "smart_198_raw", "error_total", "smart_9_raw"]:
    g = d.groupby("serial_number")[c]
    moved = (g.max() > g.min()).mean()
    print(f"{c}: share of drives whose value changes inside the window = {moved:.1%}")
# within-drive correlation of smart_9 (power-on hours) with RUL -> explains V2
w = d.groupby("serial_number").apply(lambda g: g["rul_days"].corr(g["smart_9_raw"]))
print("\nmedian within-drive corr(RUL, power-on hours):", round(w.median(), 3))
