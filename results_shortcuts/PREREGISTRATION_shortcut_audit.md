# Pre-registration: evaluation-shortcut audit

Written 2026-11-07, before any number in this protocol was computed (the protocols
already in `results_model2/inflation.csv`, rows S1–S3 below, were reported earlier and
are recomputed here unchanged). Deviations go in the log at the end.

## Question
Six evaluation shortcuts are common in published drive-failure work. How much does
each one, applied **alone** to an otherwise honest protocol, change the reported
numbers? And how much do they change them when stacked, as a typical paper does?

## Honest reference protocol (R0)
Model 2 (`models_retrain2026/A`, 5-seed LightGBM) scored on the held-out test
period 2026-01-01 → 2026-06-16: 57,594,607 drive-days, 363,405 drives, all rows,
real prevalence (0.048%). Label: failure within the next 1–14 days
(`failure_within_14d`). Threshold 0.73, fitted on validation. AUPRC 0.0779.

## Shortcuts (each applied alone to R0)
| id | shortcut | what changes |
|---|---|---|
| S1 | balanced test set | negatives undersampled at random to 1:1 (and 1:10, 1:100); 10 seeded repetitions |
| S2 | failed-vs-healthy design | negatives only from drives that never fail in the test window |
| S3 | threshold tuned on test | best F1 over every test threshold, instead of F1 at the validation threshold |
| S4 | failure day counted as a positive | label = failure within 0–14 days (adds the failure-day row, `rul_days` = 0) |
| S5 | same-day detection | label = the failure-day row itself (`failure` = 1), the classic Backblaze set-up |
| S6 | random row split | train and test rows drawn at random from the same period, so a drive's days sit on both sides |
| S7 | operator identifiers as features | from the pre-registered identifier ablation (`results_model2/infra_ablation.json`), reported, not recomputed |

S1–S5 re-score the **same** shipped Model 2 scores; nothing is retrained.

### S6 design (the only training in this study)
Both arms use the 2026 test-period rows only (the data a random-split paper would
pool), Model 2's 212 features and hyperparameters (`models/lgbm_best_params.json`,
798 trees), seed 42, one booster per arm.

- **S6-random (shortcut):** each row goes to train if `hash(serial_number, date) % 10 < 7`, else test.
- **S6-drive (control):** each **drive** goes to train if `hash(serial_number) % 10 < 7`, else test.

Training rows: all positives in the train part plus negatives sampled to 10
negatives per positive (Model 2's training ratio, 3,882,979 : 388,417). Evaluation:
every row of the test part, at real prevalence. Leakage inflation = AUPRC(S6-random)
− AUPRC(S6-drive). The honest temporal number (R0) is reported alongside for
context; it is not paired with either arm.

## Stacked protocol (S-all)
S6-random scores, with S4's label, evaluated on a 1:1 balanced sample (S1, 10
repetitions), with the F1 threshold tuned on that sample (S3). This is what a paper
combining the four most common shortcuts would report.

## Metrics
For every protocol: AUPRC, ROC-AUC, precision / recall / F1 at the 0.73 threshold
and best F1. Inflation factor = metric(protocol) / metric(R0).

Uncertainty: drive-clustered bootstrap (B = 200, seed 20261107) for the AUPRC of
R0, S4, S5, S6-random and S6-drive. S1 reports the min–max over its 10 repetitions.

## Decision rules
This is a measurement study: no system decision depends on it.
- A shortcut is **material** if its AUPRC differs from R0's by more than 0.003
  (the project's materiality margin) **and** its bootstrap CI excludes R0's point
  estimate. Rows without a CI (S1, S2, S3) are judged on the point estimate.
- S6: leakage inflation is **material** if S6-random's CI lower bound is above
  S6-drive's CI upper bound; **absent** if the two CIs overlap and |Δ| < 0.003;
  otherwise inconclusive.
- Every row is reported whether or not it is material, including any shortcut that
  lowers the numbers.

## Deviations
(none)

## Result (2026-11-07, appended after the single run; `shortcuts.csv`, `boot.json`)
| id | protocol | AUPRC [95% CI] | × R0 | verdict |
|---|---|---|---|---|
| R0 | honest | 0.0779 [0.0710, 0.0858] | 1.00 | — |
| S1 | 1:100 / 1:10 / 1:1 test | 0.461 / 0.741 / 0.917 | 5.9 / 9.5 / 11.8 | material |
| S2 | failed-vs-healthy | 0.113 | 1.45 | material |
| S3 | threshold tuned on test | best F1 0.165 vs 0.067 at the validation threshold | F1 × 2.4 | (AUPRC unchanged) |
| S4 | failure day counted | 0.0943 [0.0865, 0.1031] | 1.21 | material |
| S5 | same-day detection | 0.0220 [0.0191, 0.0262] | 0.28 | material (lowers AUPRC; ROC-AUC rises to 0.916) |
| S6 | random row split | 0.1422 [0.1307, 0.1574] | 1.83 | material; ROC-AUC 0.988 |
| S6c | split by drive (control) | 0.0861 [0.0726, 0.1011] | 1.11 | — |
| S7 | identifiers as features | 0.0797 | 1.02 | not material |
| S-all | S6 + S4 + 1:1 + tuned threshold | 0.988; ROC-AUC 0.988; precision 99.5% at 0.73; best F1 0.949 | 12.7 | material |

S6 leakage inflation (random − by-drive) = +0.056; random's CI lower bound 0.131 is above
by-drive's upper bound 0.101: **material**. No deviations from the protocol.
