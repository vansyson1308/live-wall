# LiveWall bench

- generated: 2026-12-18 23:45:50  |  seeds: [0, 1]  |  tracker: baseline
- machine: Linux x86_64 x86_64  |  machine_id: unknown

| Gate | Metric | Target | Measured | Result |
|---|---|---|---|---|
| AC-1.1 | `S1_clean.median_err_cm` | <= 0.5 | 0.1113 | PASS |
| AC-1.2 | `S1_clean.p95_err_cm` | <= 1.5 | 0.2904 | PASS |
| AC-1.3 | `S1_clean.availability` | >= 0.99 | 1 | PASS |
| AC-1.4 | `S2_hard.median_err_cm` | <= 1.0 | 0.1932 | PASS |
| AC-1.5 | `S2_hard.p95_err_cm` | <= 3.0 | 0.5454 | PASS |
| AC-1.6 | `S2_hard.availability` | >= 0.95 | 1 | PASS |
| AC-1.7 | `S3_occlusion.availability` | >= 0.85 | 0.9915 | PASS |
| AC-1.8 | `S3_occlusion.max_loss_run` | <= 6 | 1 | PASS |
| AC-1.9 | `S4_projector_feedback.false_lock_rate` | <= 0.01 | 0.01899 | FAIL |
| AC-1.10 | `S4_projector_feedback.availability` | >= 0.95 | 0.75 | FAIL |
| AC-1.11 | `S5_fast.availability` | >= 0.9 | 1 | PASS |
| AC-1.12 | `S5_fast.median_err_cm` | <= 1.5 | 0.2357 | PASS |
| AC-1.13 | `ALL.false_lock_rate` | <= 0.01 | 0.01899 | FAIL |
| AC-1.14 | `S3_occlusion.max_reacquire_frames` | <= 6 | 1 | PASS |
| AC-2.1 | `S1_clean.phys_rel_err.g` | <= 0.02 | 0.001451 | PASS |
| AC-2.2 | `S2_hard.phys_rel_err.g` | <= 0.04 | 0.001882 | PASS |
| AC-2.3 | `S1_clean.phys_rel_err.half_period` | <= 0.01 | 0.000138 | PASS |
| AC-2.4 | `S1_clean.phys_rel_err.a_along` | <= 0.03 | 0.001175 | PASS |
| AC-2.5 | `S1_clean.speed_rel_rmse` | <= 0.05 | 0.03508 | PASS |
| AC-2.6 | `S2_hard.speed_rel_rmse` | <= 0.12 | 0.07043 | PASS |
| AC-2.7 | `WALK.pos_rmse_cm` | <= 5.0 | 33.21 | FAIL |
| AC-2.8 | `WALK.vel_rmse_mps` | <= 0.15 | 0.4027 | FAIL |
| AC-2.9 | `SCALE.R1.median_rel_err` | <= 0.01 | 0.0129 | FAIL |
| AC-2.10 | `SCALE.R1.p95_rel_err_accepted` | <= 0.02 | 0.06014 | FAIL |
| AC-2.11 | `SCALE.R1.refuse_rate` | <= 0.02 | 0 | PASS |
| AC-2.12 | `SCALE.R1.coverage95` | >= 0.9 | 0 | FAIL |
| AC-2.13 | `SCALE.R2.p95_rel_err_accepted` | <= 0.05 | 0.06463 | FAIL |
| AC-2.14 | `SCALE.R2.refuse_rate` | <= 0.1 | 0 | PASS |
| AC-2.15 | `SCALE.R2.coverage95` | >= 0.88 | 0 | FAIL |
| AC-2.21 | `SCALE.R3.honest_rate` | >= 0.9 | 0 | FAIL |
| AC-2.22 | `SCALE.R4.refuse_rate` | >= 0.95 | 0.3525 | FAIL |
| AC-2.16 | `OFFPLANE.O12.pos3d_rmse_cm` | <= 6.0 | 48.49 | FAIL |
| AC-2.17 | `OFFPLANE.O12.g_rel_err` | <= 0.1 | 0.3373 | FAIL |
| AC-2.18 | `OFFPLANE.O12.speed_scale_err` | <= 0.12 | 0.2815 | FAIL |
| AC-2.19 | `OFFPLANE.flag_acc` | >= 0.95 | 0.6667 | FAIL |
| AC-2.20 | `OFFPLANE.O3.g_rel_err` | <= 0.02 | 0.00538 | PASS |
| AC-2.23 | `OFFPLANE.O3.speed_scale_err` | <= 0.03 | 0.01041 | PASS |
| AC-3.1 | `LATENCY.total.p95` | <= 25.0 | 18.13 | SKIP_MACHINE(PASS) |
| AC-3.2 | `LATENCY.total.jitter_sd` | <= 5.0 | 3.591 | SKIP_MACHINE(PASS) |
| AC-3.3 | `G2G.per_event_p95_abs_err_ms` | <= 4.2 | 7.337 | FAIL |
| AC-3.4 | `G2G.barcode_decode_rate` | >= 0.995 | 0.825 | FAIL |
| AC-3.7 | `G2G.blend_wrong_rate` | <= 0.0 | 0.05 | FAIL |
| AC-3.5 | `STAIR.median_rel_abs_err` | <= 0.1 | 0.107 | FAIL |
| AC-3.8 | `STAIR.abs_median_bias` | <= 0.05 | 0.009985 | PASS |
| AC-3.6 | `STAIR.median_trials` | <= 80 | 59 | PASS |
| AC-4.1 | `SKETCH.template_acc` | >= 0.95 | 0 | FAIL |
| AC-4.2 | `SKETCH.angle_mae_deg` | <= 3.0 | nan | MISSING |
| AC-4.3 | `SKETCH.length_rel_mae` | <= 0.05 | nan | MISSING |
| AC-4.4 | `SKETCH.unsupported_reject_rate` | >= 0.95 | 1 | PASS |
| AC-4.5 | `SKETCH.p95_latency_s` | <= 3.0 | 2.946e-06 | PASS |
| AC-5.1 | `PROJ.sim_reproj_mean_px` | <= 1.0 | 72.5 | FAIL |
| AC-5.2 | `PROJ.sim_static_registration_cm` | <= 1.0 | 20.88 | FAIL |
| AC-5.3 | `PROJ.sim_dynamic_lag_cm_at_3mps_pred` | <= 5.0 | 18.4 | FAIL |
| AC-5.4 | `STUDY.replay_identical` | >= 1 | — | MISSING |
| AC-5.5 | `STUDY.injected_delay_abs_err_ms_p95` | <= 9.0 | 15.99 | FAIL |
| AC-5.6 | `APP.frames_ok` | >= 1 | — | MISSING |
| AC-5.7 | `APP.p95_frame_ms` | <= 33.0 | — | MISSING |
| AC-6.1 | `HW.proj_cam_reproj_mean_px` | <= 3.0 | — | PENDING_HW |
| AC-6.2 | `HW.g2g_latency_p95_ms` | <= 60.0 | — | PENDING_HW |
| AC-6.3 | `HW.g2g_latency_sd_ms` | <= 8.0 | — | PENDING_HW |
| AC-6.4 | `HW.real_median_err_cm` | <= 2.0 | — | PENDING_HW |
| AC-6.5 | `HW.walk_pos_rmse_cm` | <= 8.0 | — | PENDING_HW |
| AC-6.6 | `HW.autoscale_vs_tape_rel_err` | <= 0.02 | — | PENDING_HW |
| AC-6.7 | `HW.wildtrack3d_vs_manual_median_cm` | <= 5.0 | — | PENDING_HW |
| AC-6.8 | `HW.offplane_pendulum_period_rel_err` | <= 0.01 | — | PENDING_HW |

**25 pass, 25 fail, 5 missing, 2 skipped (not reference machine), 8 pending hardware.**
