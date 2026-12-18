# Gate feasibility (reference implementations, not shipped to the agent)

| Gate | Metric | Gate value | Reference reaches | Reference |
|---|---|---|---|---|
| AC-2.5 | S1 speed rel RMSE | 0.05 | 0.03423 | quad w9, 1 mm noise (baseline tracker: 0.035) |
| AC-2.6 | S2 speed rel RMSE | 0.12 | 0.09144 | quad w13, 4 mm noise |
| AC-2.7 | WALK pos RMSE cm | 5.0 | 1.293 | CV-Kalman, heel midpoint |
| AC-2.8 | WALK vel RMSE m/s | 0.15 | 0.1345 | CV-Kalman, heel midpoint |
| AC-3.3 | G2G per-event p95 ms | 4.2 | 3.667 | 10-90% line extrapolated to 0 |
| AC-3.4 | barcode decode rate | 0.995 | 1 | true corners (perfect locator) |
| AC-3.7 | blend wrong rate | 0.0 | 0 | true corners (perfect locator) |
| AC-3.5 | STAIR median |rel err| | 0.1 | 0.09162 | 14 reversals, last 10, <= 80 trials |
| AC-3.8 | STAIR |median bias| | 0.05 | 0.02201 | same |
