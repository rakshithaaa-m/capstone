# Alarm-policy study -- pre-registration (written 2026-12-03, before any policy was scored)

Script: `42_alarm_policy.py`. Model: the shipped ensemble (scores p_A in
data/processed/retrain2026/preds_val_A.parquet and preds_test_A.parquet). No retraining.

## Metric (drive level, as in the industry FDR/FAR convention)
- A failing drive (any label-1 row in the period) is DETECTED at threshold t if its policy score is
  >= t on at least one of its label-1 rows (inside its 14-day warning window).
- A healthy drive (no label-1 row) is a FALSE ALARM if its policy score is >= t on any row.
- FAR = false alarms / healthy drives; FDR = detected / failing drives. t is set per policy so that
  FAR equals the target exactly (quantile of healthy drives' maximum score).
- Primary: FDR at FAR = 0.1%. Secondary (reported, not used to decide): FDR at FAR 0.5% and 1%,
  and drive-day AUPRC of the policy score.

## Policies
- P0  raw daily score (shipped behaviour)
- V(k,n)  voting: score_t = k-th largest raw score among the drive's last n days (today included;
  days before the drive's first row count as missing, so a drive needs k observed days).
  Grid: (2,2) (2,3) (3,3) (2,5) (3,5) (4,5) (5,5) (3,7) (4,7) (5,7) (7,7)
- M  per-drive-model calibration: isotonic regression of the label on the raw score, fitted per drive
  model that has >= 20 failing drives in the fitting data, a global isotonic fit for all other
  models; the policy score is the calibrated probability
- M+V(k,n)  voting applied to the calibrated score, same grid

## Selection (validation 2025-07-01..12-17 only)
- Voting policies are scored directly on validation.
- M and M+V are cross-fitted on validation: drives split in two halves (seed 42); calibration
  fitted on one half and applied to the other, both ways.
- Best policy = highest validation FDR at FAR 0.1%. ADOPTED only if it beats P0 by >= 2.0
  percentage points of FDR at FAR 0.1%; otherwise the raw score stays.

## Confirmation (test 2026-01-01..06-16, used once)
The adopted policy (calibration refitted on all validation drives if M is involved) and P0 are scored
on 2026; FDR at FAR 0.1% / 0.5% / 1% with a 95% drive bootstrap CI (200 resamples, seed 42) of the
FDR difference at FAR 0.1%. Reported whichever way it goes.
