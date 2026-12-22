# Gate feasibility (reference implementations, not shipped to the agent)

| Gate | Metric | Gate value | Reference reaches | Reference |
|---|---|---|---|---|
| AC-2.5 | S1 speed rel RMSE | 0.05 | 0.03558 | quad w9, 1 mm noise (baseline tracker: 0.035) |
| AC-2.6 | S2 speed rel RMSE | 0.12 | 0.09397 | quad w13, 4 mm noise |
| AC-2.7 | WALK pos RMSE cm | 5.0 | 1.293 | CV-Kalman, heel midpoint |
| AC-2.8 | WALK vel RMSE m/s | 0.15 | 0.1345 | CV-Kalman, heel midpoint |
| AC-3.3 | G2G per-event p95 ms | 4.2 | 3.667 | 10-90% line extrapolated to 0 |
| AC-3.4 | barcode decode rate | 0.995 | 1 | true corners (perfect locator) |
| AC-3.7 | blend wrong rate | 0.0 | 0 | true corners (perfect locator) |
| AC-3.5 | STAIR median |rel err| | 0.1 | 0.09162 | 14 reversals, last 10, <= 80 trials |
| AC-3.8 | STAIR |median bias| | 0.05 | 0.02201 | same |
| AC-2.9 | SCALE R1 median rel err | 0.01 | 0.004533 | MAGE-style MAP + category sharing |
| AC-2.10 | SCALE R1 p95 (accepted) | 0.025 | 0.01815 | same |
| AC-2.11 | SCALE R1 refuse rate | 0.02 | 0 | same |
| AC-2.12 | SCALE R1 coverage95 | 0.9 | 0.9775 | same |
| AC-2.13 | SCALE R2 p95 (accepted) | 0.05 | 0.02552 | same + RANSAC |
| AC-2.14 | SCALE R2 refuse rate | 0.1 | 0.055 | same |
| AC-2.15 | SCALE R2 coverage95 | 0.88 | 0.9259 | same |
| AC-2.21 | SCALE R3 honest rate | 0.9 | 1 | same |
| AC-2.22 | SCALE R4 refuse rate | 0.95 | 0.975 | same |
| AC-2.16 | OFFPLANE O1+O2 pos3d RMSE cm | 6.0 | 3.777 | size-depth, causal 1/r fit, plane snap |
| AC-2.17 | OFFPLANE O1+O2 g rel err | 0.1 | 0.09112 | same |
| AC-2.18 | OFFPLANE O1+O2 speed scale err | 0.12 | 0.08651 | same |
| AC-2.19 | OFFPLANE flag accuracy | 0.95 | 1 | depth trend over the clip < 15 cm |
| AC-2.20 | OFFPLANE O3 g rel err | 0.02 | 0.00538 | same |
| AC-2.23 | OFFPLANE O3 speed scale err | 0.03 | 0.01041 | same |
| AC-4.1 | SKETCH template accuracy | 0.95 | 0.9611 | stroke primitives + template rules |
| AC-4.2 | SKETCH angle MAE deg | 3.0 | 0.8356 | same |
| AC-4.3 | SKETCH length rel MAE | 0.05 | 0.01968 | same |
| AC-4.4 | SKETCH unsupported reject | 0.95 | 1 | same |
| AC-4.5 | SKETCH p95 latency s | 3.0 | 0.0006338 | same |
| AC-5.1 | PROJ reprojection px | 1.0 | 0.8622 | white/black-normalised checkerboard, 4 captures |
| AC-5.2 | PROJ static registration cm | 1.0 | 0.3928 | same |
| AC-5.3 | PROJ lag p95 cm at 3 m/s | 5.0 | 2.709 | quadratic fit of last 8 frames |
| AC-5.4 | STUDY replay identical | 1 | 1 | seeded interleaving, replay from logged answers |
| AC-5.5 | STUDY injected delay p95 ms | 9.0 | 7.714 | nearest captured frame |
| AC-5.6 | APP headless frames ok | 1 | 1 | baseline tracker + overlay loop |
| AC-5.7 | APP p95 frame ms (ref machine) | 33.0 | 4.057 | same (this machine) |
| AC-3.9 | G2G reversed strip refused | 0.99 | 1 | MSB fixed to 1, two lowest bits equal (decode 1.000, blend wrong 0.000) |
| AC-3.10 | G2G video per-event p95 ms | 2.0 | 1.097 | ROI means, partial-frame LED onset, rise line for the wall |
| AC-3.11 | G2G video detect rate | 0.98 | 1 | same |
| AC-3.12 | G2G video spurious events | 0 | 0 | same |
| AC-5.8 | APP_PROJ marker present | 0.95 | 0.9915 | colour tracker + quadratic predictor + checkerboard calibration |
| AC-5.9 | APP_PROJ marker err p95 cm | 2.0 | 1.213 | same |
| AC-5.10 | APP latency mode same-frame rate | 1 | 1 | ROI brightness over a running baseline |
| AC-5.11 | APP latency mode false frames | 0 | 0 | same |
| AC-5.12 | LOOP markers > 2 cm off | 0.005 | 0 | ring 1.7-2.3 ball radii, shipped tracker, no light model |
| AC-5.13 | LOOP marker present | 0.97 | 1 | same |
| AC-5.14 | LOOP longest gap, frames | 1 | 0 | same |
| AC-5.15 | LOOP ghost frames | 0 | 0 | same |
