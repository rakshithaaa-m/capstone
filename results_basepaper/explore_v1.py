"""Exploratory (not pre-registered): why does V1 not beat the mean on 2021-23?
(a) grouped 5-fold by drive inside the 2013-2019 training drives, (b) same with a random 20% of
2021-23 test drives held out vs trained on the other test drives (era shift check)."""
import json
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

sys.stdout.reconfigure(encoding="utf-8")
df = pd.read_parquet("data/processed/basepaper/rows.parquet")
d = df[df["model"] == "ST4000DM000"].copy()
fd = pd.to_datetime(d["failure_date"])
d["set"] = np.where(fd <= "2019-12-31", "train", np.where(fd <= "2020-12-31", "val",
                    np.where(fd <= "2023-03-31", "test", "after")))
feats = json.load(open("models/lgbm_feature_cols.json"))["feature_cols"]
P = dict(objective="regression", learning_rate=0.03, num_leaves=63, min_child_samples=50,
         feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, verbose=-1, n_jobs=10, seed=42)


def cv(part, name):
    part = part.reset_index(drop=True)
    out = []
    for tr, te in GroupKFold(5).split(part, groups=part["serial_number"]):
        m = lgb.train(P, lgb.Dataset(part.loc[tr, feats], part.loc[tr, "rul_days"]), 300)
        p = np.clip(m.predict(part.loc[te, feats]), 1, 60)
        y = part.loc[te, "rul_days"].to_numpy(float)
        base = part.loc[tr, "rul_days"].mean()
        out.append((np.sqrt(np.mean((y - p) ** 2)), np.sqrt(np.mean((y - base) ** 2))))
    o = np.array(out)
    print(f"{name}: grouped 5-fold RMSE model {o[:, 0].mean():.2f} vs mean-baseline {o[:, 1].mean():.2f}")


cv(d[d["set"] == "train"], "within 2013-2019 failures")
cv(d[d["set"] == "test"], "within 2021-2023 failures")
