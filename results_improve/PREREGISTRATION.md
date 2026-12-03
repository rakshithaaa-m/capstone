# Improvement study -- pre-registration (written 2026-12-02, before any candidate was trained)

Script: `41_improve_study.py`. Reference: the shipped model (arm A of Stage 29: 1:10 undersampled
2013-04-10..2025-06-16 sample, models/lgbm_best_params.json, seeds 42/7/13/99/23).

Finding that motivates C1: `subsample = 0.70` was set but `subsample_freq` was left at 0, so
LightGBM never bagged rows; only column sampling (0.90) was active.

## Candidates (each a five-seed ensemble, same 212 features)
- C0  reference parameters (re-fitted identically, scored on the same validation sample)
- C1  C0 + subsample_freq = 1 (row bagging actually on)
- C2  Optuna re-tune, 30 TPE trials (seed 42, single model per trial), subsample_freq = 1,
      n_estimators 300-2500, learning_rate 0.005-0.1, num_leaves 15-255, max_depth 3-12,
      min_child_samples 5-200, subsample 0.5-1.0, colsample_bytree 0.5-1.0, reg_alpha and
      reg_lambda 1e-3-10 (log)
- C3a / C3b  C0 + sample weight 0.5 ** (age / H), age = years before 2025-06-16, H = 1 / 3
- C4a / C4b  C0 on a 1:5 sample (half the 1:10 negatives, seed 42) / a fresh 1:20 sample
- C5  combination of every component (C1/C2 parameters, best C3, best C4) whose own candidate
      beats C0 on validation; not run if none does

## Selection (validation only)
Validation = 2025-07-01..2025-12-17 rows: all positives plus 2% of negatives (seed 42), negatives
weighted 50, so weighted AUPRC estimates full-prevalence AUPRC. Every candidate is scored on this
same sample. The winner is the candidate with the highest validation AUPRC; it is ADOPTED only if
it beats C0 by >= 0.003 (the project's materiality margin). Otherwise the shipped model stays.

## Confirmation (test, used once)
Only the adopted candidate is scored on 2026-01-01..2026-06-16 at real prevalence and compared with
the shipped model: AUPRC difference with a 95% drive-cluster bootstrap CI (200 resamples). The
result is reported whichever way it goes. If adopted, every downstream stage is re-run before any
number in the report or paper changes.
