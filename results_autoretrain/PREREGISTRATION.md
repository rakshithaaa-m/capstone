# Automatic retraining -- pre-registration (written 2026-12-03, before any retrained model existed)

Script: `43_auto_retrain.py`. Purpose: close the loop from the drift monitor to a retrained model,
with an automatic quality gate and a human approval step, and measure on 2026 whether the
retrained model would have helped.

## Pipeline (what runs automatically when the monitor says RETRAIN)
1. Trigger: the drift monitor's first RETRAIN month (results_deploy2026/drift.json, `first_retrain`,
   2026-04); the job runs on the first day of the next month (2026-05-01).
2. Data: every row labelled by the trigger date. Labels need 14 future days, so rows up to
   trigger - 15 days (2026-04-16) are usable. Gate window = the last 17 labelled days
   (2026-03-31..04-16); training window = 2013-04-10..2026-03-16 (14-day gap before the gate).
3. Training sample: the shipped 1:10 sample (to 2025-06-16) plus the same 1:10 rule on
   2025-06-17..2025-12-17 (features_test.parquet) and 2026-01-01..2026-03-16 (2026 features);
   2025-12-18..31 is skipped because its labels were incomplete in that file. Same 212 features,
   same parameters (models/lgbm_best_params.json), same five seeds: the shipped recipe, no re-tuning.
4. Recalibration: the challenger's alert threshold is set on the gate window so its alert share
   equals the reference alert share of the validation period (0.639% of drive-days), restoring
   the planned workload.
5. Gate: PROMOTE-PENDING-APPROVAL if challenger AUPRC on the gate window >= champion AUPRC - 0.003;
   otherwise REJECT and keep the champion. A promotion request JSON is written; nothing replaces the
   deployed model until an operator approves it.

## Replay outcome (measured once, 2026-05-01..06-16, after the trigger)
Champion (shipped model, threshold 0.73) vs challenger (its recalibrated threshold): drive-day
AUPRC with a 95% drive bootstrap CI of the difference (200 resamples, seed 42), alert ratio against
the validation reference share, precision and recall at each model's threshold. Reported whichever
way it goes.
