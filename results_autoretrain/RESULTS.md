# Automatic retraining -- results (pre-registration: PREREGISTRATION.md)

Run 2026-12-03 with `43_auto_retrain.py run` then `replay`. Promotion request:
`promotion_request.json` (status PROMOTE_PENDING_APPROVAL; `python 43_auto_retrain.py approve`
is the operator step and has not been run).

## Pipeline run
- Trigger: drift monitor RETRAIN in 2026-04 -> job dated 2026-05-01.
- Training: 4,852,394 rows (426,545 positives) = shipped sample + 580,998 newly labelled rows
  (2025-06-17..2026-03-16, 1:10); shipped recipe, five seeds (about 1.5 min each).
- Gate window 2026-03-31..04-16 (5.9M drive-days): champion AUPRC 0.109, challenger 0.117 -> PASS.
  Champion alert volume there was already 1.27x the planned level.
- Recalibrated challenger threshold: 0.714 (restores the validation alert share of 0.639%).

## Replay after the trigger (2026-05-01..06-16, 16.6M drive-days, 7,556 positives)
| | Champion (shipped, 0.73) | Challenger (retrained, 0.714) |
|---|---|---|
| Drive-day AUPRC | 0.0731 | **0.0786** |
| Difference [95% drive bootstrap CI] | | +0.0054 [-0.0003, +0.0108] |
| Alert volume vs plan | 1.27x | **0.99x** |
| Precision at threshold | 3.2% | **4.0%** |
| Recall at threshold | 57.3% | 54.9% |

Reading: retraining when the monitor fired would have brought alert volume back to plan (1.27x ->
0.99x) and raised alert precision by about a quarter (3.2% -> 4.0%), at 2.4 points less recall,
with a 7% higher AUPRC whose interval only just includes zero. The monitor -> retrain -> gate ->
approval loop works end to end in about 25 minutes plus scoring.
