# Improvement study -- results (pre-registration: PREREGISTRATION.md)

Run 2026-12-02/03. Scripts: `41_improve_study.py` (selection, test scoring), `41b_improve_test_ci.py`
(the test CI on the saved scores; the run was stopped at the CI step and finished with this script).

## Selection on validation (2025-07-01..12-17, weighted 2% negative sample, 5-seed ensembles)
| Candidate | Change | Val AUPRC | vs C0 |
|---|---|---|---|
| C0 | shipped parameters | 0.0840 | - |
| C1 | row bagging actually on (subsample_freq = 1) | 0.0858 | +0.0018 |
| C2 | Optuna re-tune (30 trials) | **0.0927** | **+0.0087** |
| C3a | recency weights, half-life 1 year | 0.0865 | +0.0025 |
| C3b | recency weights, half-life 3 years | 0.0856 | +0.0016 |
| C4a | 1:5 undersampling | 0.0803 | -0.0037 |
| C4b | 1:20 undersampling | 0.0852 | +0.0012 |
| C5 | C2 + C3a + C4b | 0.0902 | +0.0062 |

C2 adopted by the pre-registered rule (>= +0.003 on validation). C2 parameters: c2_params.json
(2,217 trees, learning rate 0.030, 59 leaves, depth 7, min_child_samples 197, subsample 0.75 with
bagging on, colsample 0.95, L1 0.093, L2 0.187).

## Confirmation on 2026 (57.6M drive-days, 363,405 drives, real prevalence)
| | Shipped | C2 |
|---|---|---|
| Drive-day AUPRC | 0.0779 | 0.0807 |
| Difference [95% drive-cluster bootstrap CI, B=200] | | +0.0028 [+0.0001, +0.0059] |
| Resamples where C2 is better | | 97.5% |
| Drive-day ROC-AUC | 0.886 | 0.882 |
| Drive-level AUPRC | 0.459 | 0.467 |
| Drive-level ROC-AUC | 0.908 | 0.907 |

Reading: re-tuning gives a small, statistically detectable AUPRC gain on 2026 (+3.6% relative, CI
just above zero), about a third of the validation gain and just under the 0.003 materiality margin;
ROC-AUC does not improve. Row-level ranking gains are concentrated at the top of the list.

Also found: `subsample = 0.70` in the shipped parameters was never active (subsample_freq = 0).
