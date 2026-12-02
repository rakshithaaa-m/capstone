# Grouped 5-fold drive-holdout validation (Review 3 request)

Script: `40_drive_holdout_cv.py` (design fixed in its docstring before results). Run 2026-12-01.

- 468,070 drives in the training window (2013-04-10 .. 2025-06-16), shuffled (seed 42) into
  5 folds of 93,614 drives; assignment in `drive_folds.csv`.
- Fold k: every row of fold-k drives removed from the shipped training sample
  (about 852k of 4.27M rows); same features, parameters and five seeds; nothing re-tuned.
- Test: 2026-01-01 .. 2026-06-16 at the real failure rate, timestamps unchanged. Each drive is
  scored only by the ensemble that never saw it ("unseen") and, on the same rows, by the
  shipped model that trained on its earlier rows ("seen").
- 319,133 test drives (52.4M drive-days, 2,288 failing) belong to a fold; the 44,272 drives first
  seen after the training window belong to none and are excluded here.

| Metric (mean +- SD over 5 folds) | Unseen drives | Seen (shipped model, same rows) |
|---|---|---|
| Drive-day AUPRC | 0.074 +- 0.006 | 0.077 +- 0.005 |
| x chance | 150 +- 13 | 156 +- 11 |
| Drive-level ROC-AUC | 0.918 +- 0.011 | 0.916 +- 0.009 |
| Failing drives with a HIGH day in the warning window | 71.3% +- 1.3 | 71.6% +- 1.1 |
| ... HIGH or MEDIUM | 85.7% +- 1.7 | 85.6% +- 1.4 |
| Precision at alert threshold 0.73 | 3.5% | 3.5% |
| Recall at alert threshold 0.73 | 58.3% | 58.9% |

Pooled AUPRC: 0.0729 unseen vs 0.0763 seen (-4.5% relative), smaller than the fold-to-fold SD.
Drive-level ROC-AUC and tier capture are unchanged.

Conclusion: the model generalises to drives whose history it never saw; the 2026 test result
does not depend on having trained on the same drives.

Note: "HIGH catch" here counts a failing drive as caught if any day in its 14-day warning window is
HIGH; the headline 67.3% uses the shipped tier report's definition and the full fleet, so the
two numbers are not directly comparable. Compare unseen vs seen within this table only.
