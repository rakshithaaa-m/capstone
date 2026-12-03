# Fresh Q3 2026 evaluation -- pre-registration (written 2026-12-03, before the Q3 data was opened)

Script: `44_fresh_q3_2026.py`. Data: Backblaze `data_Q3_2026.zip` (official bucket, uploaded
2026-11-03), 2026-07-01..09-30, never used by any model, threshold, tier or study in this project.
History for rolling features and within-quarter forward fill: the raw 2026-06 rows (Q2 file).

## Pipeline (unchanged)
Same cleaning and feature code as the 2026 H1 evaluation (28_fresh_2026.build_features: Stage 2
cleaning, training medians, Stage 3 labels/rolling/tenure features, days_since_install from first
appearance). Label: failure within 1..14 days. Evaluation window: 2026-07-01..2026-09-16 (the last day
with a full 14-day follow-up).

## Models (frozen, nothing refitted on Q3)
- Shipped model (models_retrain2026/A), alert threshold 0.73, tiers HIGH >= 0.721, MEDIUM >= 0.033
- Auto-retrained model (models_autoretrain, from 43_auto_retrain.py), recalibrated threshold 0.714

## Reported (all, whichever way they go)
1. Shipped model on Q3: drive-day AUPRC with 95% drive-cluster bootstrap CI (200), lift, drive-level
   ROC-AUC, HIGH and HIGH+MEDIUM capture of failing drives (any label-1 row in the tier), FDR at
   drive-level FAR 0.1% / 0.5% / 1%, precision and recall at 0.73.
2. Auto-retrained vs shipped on the same rows: AUPRC difference with 95% drive bootstrap CI, alert
   volume against the validation reference share (0.639%), precision and recall at each threshold.
3. Drift monitor for 2026-07, -08, -09 on the shipped model: alert ratio, PSI against the validation
   score deciles, status by the existing limits (RETRAIN 1.25 / 0.25; WARN 1.10 / 0.10).
