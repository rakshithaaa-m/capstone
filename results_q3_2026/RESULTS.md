# Fresh Q3 2026 evaluation -- results (pre-registration: PREREGISTRATION.md)

Run 2026-12-03 (`44_fresh_q3_2026.py`, log `run.log`). Data: Backblaze data_Q3_2026.zip (zip test
passed, 92 daily files). Evaluation window 2026-07-01..09-16: 28.2M drive-days, 371,790 drives,
1,056 failing drives, 10,761 positive rows, prevalence 0.038%.

## Shipped model on completely new data
| Metric | Q3 2026 | (H1 2026 test, for reference) |
|---|---|---|
| Drive-day AUPRC [95% CI] | 0.062 [0.052, 0.074] | 0.078 [0.070, 0.086] |
| Lift over prevalence | 163x | 162x |
| Drive-level ROC-AUC | 0.893 | 0.908 |
| HIGH captures (failing drives) | 68.4% (HIGH = 1.2% of fleet) | 67% (1.3%) |
| HIGH + MEDIUM captures | 83.5% | 84% |
| FDR at FAR 0.1% / 0.5% / 1% | 20.1% / 44.7% / 55.9% | 19.7% / 51.7% / 63.3% |
| Precision / recall at 0.73 | 2.5% / 55.7% | 3.6% / 57.4% |

AUPRC is lower because Q3 has fewer failures (prevalence 0.038% vs 0.048%); the lift over chance is
unchanged (163x vs 162x), and the tiers catch the same share of failing drives.

## Drift monitor on Q3
July, August, September: alert volume 1.35x, 1.36x, 1.35x the planned level -> RETRAIN every month
(PSI 0.011-0.021, i.e. the score distribution barely moved; the monitor fires on alert volume).

## Auto-retrained model (43_auto_retrain.py, frozen since 2026-12-03) vs shipped, same rows
| | Shipped (0.73) | Auto-retrained (0.714) |
|---|---|---|
| Drive-day AUPRC | 0.0622 | **0.0700** |
| Difference [95% drive bootstrap CI] | | **+0.0078 [+0.0031, +0.0125]** |
| FDR at FAR 0.1% / 0.5% / 1% | 20.1% / 44.7% / 55.9% | **22.5% / 47.4% / 58.7%** |
| Alert volume vs plan | 1.35x | **1.04x** |
| Precision / recall at threshold | 2.5% / 55.7% | **3.0%** / 52.7% |

Reading: on data no model or study had seen, the shipped model keeps its lift and tier capture, and
the automatically retrained model (trained only on data to 2026-03-16) is significantly better
(+12.6% AUPRC, CI excludes zero), restores the planned alert volume and detects more failing drives
at every fixed false-alarm rate. This confirms the May-June replay with a larger, independent window.
