# Alarm-policy study -- results (pre-registration: PREREGISTRATION.md)

Run 2026-12-03 on validation (2025-07-01..12-17) with the shipped model's scores. Full table:
`validation_policies.csv`.

| Policy | FDR at FAR 0.1% | FDR at 0.5% | FDR at 1% |
|---|---|---|---|
| **P0 raw daily score** | **17.2%** | 39.4% | 50.2% |
| Best voting, V(2,5) (2 of the last 5 days) | 16.9% | 40.5% | 50.7% |
| Strictest voting, V(7,7) | 13.2% | 33.1% | 43.5% |
| Per-model calibration (M, cross-fitted) | 15.2% | 39.3% | 50.1% |
| Best combination, M+V(2,3) / M+V(2,5) | 16.3% | 39.6% / 39.6% | 49.6% / 50.3% |

Decision: no policy beat the raw score at FAR 0.1% (adoption needed +2.0 points); nothing adopted,
the 2026 test was not used.

Reading: requiring several high-risk days lowers detection at every strict false-alarm rate, so the
warning signal for many failing drives is short-lived (a few days) rather than a sustained rise;
voting removes true alarms as well as false ones. Per-drive-model calibration did not help either:
LightGBM already receives the SMART attributes that distinguish models, and per-model isotonic fits
on few failures add noise. The raw daily score stays.
