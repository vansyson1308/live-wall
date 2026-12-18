# QUESTIONS — for the owner's QC

When a gate looks wrong or blocked: gate id, what was tried (PRs), numbers on seeds 0 and 2000, why
you think the gate or the referee is wrong. Never change a protected file instead.

## Q-3 (2026-12-18) Protected test crashes when the scale estimator refuses an R3 scene (D-013 vs test)
- Shipped meanwhile (WS-B round B2, branch `wsB/mage-scale`): D-013's ±5% width refusal is kept for
  every scene that contains a manufactured ruler. Scenes made only of looked-up sizes from ≥ 2
  categories get the MAP with an honest interval (looked-up categories pooled as a geometric mean, so k
  categories do not shrink it like 1/√k; R3 half-width median ±23%) and the reason "approximate … put
  an A4 sheet on the wall for a precise scale". A single looked-up category is refused.
- Strict D-013 is one line: `livewall/scale.py: STRICT_D013 = True`. Both variants measured with the
  referee's `bench_scale` (seed 0 / seed 2000): identical on R1, R2, R4; R3 honest 1.000 / 1.000 in
  both (shipped: covered 400/400; strict: refuse 1.0), but strict makes `test_r3_is_actually_biased`
  raise TypeError. Flip the constant once the test skips refused scenes.
