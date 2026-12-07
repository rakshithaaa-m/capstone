# Pre-registration: base-paper comparison (RUL regression, Ding et al., ISPA 2024)

**Written:** 2026-12-07, before any model in this study is trained or scored.
**Script:** `45_base_paper_rul.py`. Outputs go to `results_basepaper/`.
Nothing here changes the shipped model, tiers, queue, urgency model or agent.

## 1. Why this run exists

Our headline results are whole-fleet early-warning metrics (AUPRC at the real failure rate).
The base paper (J. Ding, H. Li, J. Li, "MLP-LightGBM hard drive failure prediction with transfer
learning performance", IEEE ISPA 2024) reports remaining-useful-life (RUL) regression on failing
drives only, so the two sets of numbers cannot be put side by side. This study repeats the base
paper's protocol on our cleaned data and features so that one number can be compared directly.

## 2. The base paper's protocol (from the paper, Sections II and IV)

| item | base paper |
|---|---|
| drives | Seagate ST4000DM000 (Table II repeats this for 7 other Seagate models) |
| rows | the 60 days before each failure, failing drives only |
| target | RUL = failure date − record date, so 1 the day before failure, up to 60 |
| split | train Jan 2013 – Dec 2019, validation Jan – Dec 2020, test Jan 2021 – Mar 2023 |
| metrics | RMSE (also the training loss) and MAE, in days |
| result (ST4000DM000) | train RMSE 4.50, **test RMSE 5.04, test MAE 2.74** |
| preprocessing | linear interpolation of gaps; each drive's series normalised to [0, 255] "with a single hard disk as the center"; time-processing MLP; LightGBM regressor |

## 3. Our protocol

- **Data.** Our cleaned Backblaze data and the same backward-looking feature set the shipped model
  uses (`models/lgbm_feature_cols.json`), filtered to `model = ST4000DM000`.
- **Rows.** Drives with a recorded failure; rows with RUL 1 to 60 (`rul_days` from Stage 3: failure
  date − record date). The failure day itself (RUL 0) is excluded, as in the base paper.
- **Split.** By the drive's **failure date**: train if it fails in 2013–2019, validation 2020,
  test 2021-01-01 to 2023-03-31. A drive's 60-day window is never split across sets.
  (The paper does not say whether it splits by row date or failure date; failure date avoids a
  window straddling two sets. Recorded as an interpretation.)
- **Inputs.** The feature columns only; `rul_days`, targets, `serial_number`, `date`, `model`,
  `failure` and censoring flags are never inputs.

### Variants

| id | model | role |
|---|---|---|
| **V0** | predict the training-set mean RUL | floor: what "no information" scores |
| **V1** | LightGBM regressor (L2), our backward-looking features | **primary** comparison |
| **V2** | V1 inputs plus each core SMART column min–max scaled **per drive over its whole 60-day window** | diagnostic: imitates the base paper's per-drive normalisation |

V1 and V2 settings, fixed now: `objective=regression`, `learning_rate=0.03`, `num_leaves=63`,
`min_child_samples=50`, `feature_fraction=0.8`, `bagging_fraction=0.8`, `bagging_freq=1`,
up to 5,000 rounds with early stopping (100 rounds) on validation RMSE; seeds {42, 7, 13, 99, 23},
predictions averaged. No other tuning. Predictions are clipped to [1, 60].

V2 note: scaling a drive over its whole window uses values from days **after** the row being
scored. It is not deployable; it is run only to see whether that preprocessing step can by itself
explain a low RMSE.

## 4. Metrics and uncertainty

Test RMSE and MAE in days for V0, V1, V2. 95% CIs by drive-clustered bootstrap, B = 1000,
seed 20261207. Also reported: train and validation RMSE, the number of drives and rows per set,
and RMSE by RUL band (1–7, 8–14, 15–30, 31–60 days).

**Secondary (if time allows on 2026-12-08, same rules):** the same V0/V1 for the other base-paper
Table II models that have enough failures in our data, each trained on its own drives; and the
ST4000DM000-trained V1 applied to those models' test windows (the paper's transfer setting).

## 5. Reading rules (fixed now)

- **Comparison with the paper (V1 vs 5.04 days RMSE):** within ±1.0 day → "comparable";
  more than 1.0 day lower → "lower than the paper"; more than 1.0 day higher → "higher than the paper".
  Always stated together with V0, and with the caveat that preprocessing and code differ.
- **Normalisation diagnostic (V2 vs V1):** if V2's test RMSE is at least 30% below V1's, we report
  that per-drive whole-window normalisation alone gives a large RMSE drop, consistent with it
  carrying information about position in the window. We do not claim this is what happened in the
  base paper; we cannot run their code.
- Whatever the outcome, results are reported in the paper, report and slides. No result changes
  the shipped system: our model is built for whole-fleet early warning, not countdown accuracy on
  drives already known to be failing.
