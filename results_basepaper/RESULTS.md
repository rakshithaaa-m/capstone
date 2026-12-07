# Results: base-paper comparison (RUL regression, Ding et al. protocol)

Pre-registration: `PREREGISTRATION.md` (committed 1206490 before any model was trained).
Script: `45_base_paper_rul.py`. Run 2026-12-07. Outputs: `primary_ST4000DM000.json`, `secondary.json`,
`test_preds_*.parquet`, logs.

## Data (ST4000DM000, failing drives, RUL 1–60 days, split by failure date)

| set | failure dates | drives | rows |
|---|---|---|---|
| train | 2013 – 2019 | 3,838 | 221,720 |
| validation | 2020 | 269 | 16,130 |
| test | Jan 2021 – Mar 2023 | 1,138 | 67,586 |

## Primary result (test, 95% drive-clustered bootstrap CIs, B = 1000)

| variant | RMSE (days) | MAE (days) |
|---|---|---|
| Base paper (reported) | 5.04 | 2.74 |
| V0: predict the training mean | 17.30 [17.29, 17.31] | 14.98 |
| **V1: LightGBM, our backward-looking features** | **17.28 [17.27, 17.30]** | **14.94** |
| V2: V1 + per-drive min–max over the whole 60-day window (not deployable) | 1.92 [1.78, 2.06] | 1.11 |

Early stopping chose 6–9 trees for V1 (validation RMSE 17.26) and 113–123 for V2 (1.33).

RMSE by RUL band (V0 / V1 / V2): 1–7 days 26.3 / 24.8 / 3.8; 15–30 days 9.0 / 7.9 / 1.1;
31–60 days 17.5 / 18.6 / 1.3.

## Reading (rules fixed in the pre-registration)

- **V1 vs the paper:** 17.28 vs 5.04, more than 1 day higher → **"higher than the paper"**. V1 is
  essentially the same as predicting the average (17.30): on failing drives, our backward-looking
  SMART features carry almost no information about *how many* days are left inside the last 60.
- **Normalisation diagnostic:** V2 is 89% below V1 (threshold 30%) → **per-drive whole-window
  normalisation alone gives a very large RMSE drop.** The mechanism is direct: power-on hours
  (SMART 9) rise by one day per day, so within a drive its correlation with RUL is −1.0; scaled
  between the window's own minimum and maximum it *is* the position in the window, i.e. the answer.
  Any per-drive scaling that uses the whole window (including future days) leaks this.
  We do not claim this is what happened in the base paper; we cannot run its code. Our result is
  consistent with a low RMSE coming from preprocessing that sees the whole window, rather than from
  SMART degradation signals.

## Secondary (other base-paper Table II models, same rules)

| model | test drives | paper RMSE | V0 | V1 |
|---|---|---|---|---|
| ST12000NM0007 | 236 | 5.81 | 17.31 | 17.25 |
| ST8000NM0055 | 689 | 5.89 | 17.29 | 17.29 |
| ST8000DM002 | 372 | 5.86 | 17.32 | 17.34 |

Skipped (fewer than 30 failing drives in a set in our data): ST3000DM001, ST12000NM0008 (8 train),
ST31500341AS, ST31500541AS.
Transfer (ST4000DM000-trained V1 on other models' test windows): RMSE 17.09–17.27, again at the
mean-baseline level.

## Exploratory checks (after the pre-registered analysis; not gates)

`sanity_check.py`, `explore_v1.py`:
- 58.2 rows per drive on average (most drives have all 60 days); RUL range 1–60 as intended.
- Only 20% of drives change SMART 5 and 52% change the total error count inside their 60 days, so
  many failing drives look the same 60 days and 5 days before failure.
- Grouped 5-fold by drive **within** 2013–2019: RMSE 16.88 vs mean 17.33; within 2021–2023: 16.93 vs
  17.30. So the null is not caused by the train/test era gap.
- Strongest pooled rank correlation with RUL: SMART 195 normalised (ρ = −0.42).

## What this means for the project

The two tasks differ. Predicting the exact day of failure for drives already known to fail is
hard to do honestly from SMART data; detecting *which* drives in the whole fleet are entering the
14-day failure window works (AUPRC 0.078, 162× chance). This supports the project's choice to rank
and tier drives and to use a survival model only for relative urgency, not for a day count.
