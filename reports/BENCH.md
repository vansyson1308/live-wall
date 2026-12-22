# LiveWall bench

- generated: 2026-12-22 20:12:55  |  seeds: [0, 1]  |  tracker: baseline
- machine: Linux x86_64 x86_64  |  machine_id: unknown

| Gate | Metric | Target | Measured | Result |
|---|---|---|---|---|
| AC-1.1 | `S1_clean.median_err_cm` | <= 0.5 | 0.1118 | PASS |
| AC-1.2 | `S1_clean.p95_err_cm` | <= 1.5 | 0.288 | PASS |
| AC-1.3 | `S1_clean.availability` | >= 0.99 | 1 | PASS |
| AC-1.4 | `S2_hard.median_err_cm` | <= 1.0 | 0.1895 | PASS |
| AC-1.5 | `S2_hard.p95_err_cm` | <= 3.0 | 0.5275 | PASS |
| AC-1.6 | `S2_hard.availability` | >= 0.95 | 1 | PASS |
| AC-1.7 | `S3_occlusion.availability` | >= 0.85 | 1 | PASS |
| AC-1.8 | `S3_occlusion.max_loss_run` | <= 6 | 0 | PASS |
| AC-1.9 | `S4_projector_feedback.false_lock_rate` | <= 0.01 | 0 | PASS |
| AC-1.10 | `S4_projector_feedback.availability_pooled` | >= 0.97 | 1 | PASS |
| AC-1.15 | `S4_projector_feedback.availability` | >= 0.7 | 1 | PASS |
| AC-1.11 | `S5_fast.availability` | >= 0.9 | 1 | PASS |
| AC-1.12 | `S5_fast.median_err_cm` | <= 1.5 | 0.2076 | PASS |
| AC-1.13 | `ALL.false_lock_rate` | <= 0.01 | 0 | PASS |
| AC-1.14 | `S3_occlusion.max_reacquire_frames` | <= 6 | 0 | PASS |
| AC-2.1 | `S1_clean.phys_rel_err.g` | <= 0.02 | 0.001451 | PASS |
| AC-2.2 | `S2_hard.phys_rel_err.g` | <= 0.04 | 0.001872 | PASS |
| AC-2.3 | `S1_clean.phys_rel_err.half_period` | <= 0.01 | 0.000318 | PASS |
| AC-2.4 | `S1_clean.phys_rel_err.a_along` | <= 0.03 | 0.001175 | PASS |
| AC-2.5 | `S1_clean.speed_rel_rmse` | <= 0.05 | 0.03104 | PASS |
| AC-2.6 | `S2_hard.speed_rel_rmse` | <= 0.12 | 0.07049 | PASS |
| AC-2.7 | `WALK.pos_rmse_cm` | <= 5.0 | 0.9555 | PASS |
| AC-2.8 | `WALK.vel_rmse_mps` | <= 0.15 | 0.1013 | PASS |
| AC-2.9 | `SCALE.R1.median_rel_err` | <= 0.01 | 0.004554 | PASS |
| AC-2.10 | `SCALE.R1.p95_rel_err_accepted` | <= 0.025 | 0.01583 | PASS |
| AC-2.11 | `SCALE.R1.refuse_rate` | <= 0.02 | 0 | PASS |
| AC-2.12 | `SCALE.R1.coverage95` | >= 0.9 | 0.9875 | PASS |
| AC-2.13 | `SCALE.R2.p95_rel_err_accepted` | <= 0.05 | 0.01661 | PASS |
| AC-2.14 | `SCALE.R2.refuse_rate` | <= 0.1 | 0.0225 | PASS |
| AC-2.15 | `SCALE.R2.coverage95` | >= 0.88 | 0.9821 | PASS |
| AC-2.21 | `SCALE.R3.honest_rate` | >= 0.9 | 1 | PASS |
| AC-2.22 | `SCALE.R4.refuse_rate` | >= 0.95 | 0.975 | PASS |
| AC-2.16 | `OFFPLANE.O12.pos3d_rmse_cm` | <= 6.0 | 4.175 | PASS |
| AC-2.17 | `OFFPLANE.O12.g_rel_err` | <= 0.1 | 0.07395 | PASS |
| AC-2.18 | `OFFPLANE.O12.speed_scale_err` | <= 0.12 | 0.06788 | PASS |
| AC-2.19 | `OFFPLANE.flag_acc` | >= 0.95 | 1 | PASS |
| AC-2.20 | `OFFPLANE.O3.g_rel_err` | <= 0.02 | 0.005382 | PASS |
| AC-2.23 | `OFFPLANE.O3.speed_scale_err` | <= 0.03 | 0.01045 | PASS |
| AC-3.1 | `LATENCY.total.p95` | <= 25.0 | 9.535 | SKIP_MACHINE(PASS) |
| AC-3.2 | `LATENCY.total.jitter_sd` | <= 5.0 | 1.841 | SKIP_MACHINE(PASS) |
| AC-3.3 | `G2G.per_event_p95_abs_err_ms` | <= 4.2 | 0.6628 | PASS |
| AC-3.4 | `G2G.barcode_decode_rate` | >= 0.995 | 1 | PASS |
| AC-3.7 | `G2G.blend_wrong_rate` | <= 0.0 | 0 | PASS |
| AC-3.9 | `G2G.reversed_reject_rate` | >= 0.99 | 1 | PASS |
| AC-3.10 | `G2G_VIDEO.per_event_p95_abs_err_ms` | <= 2.0 | 0.06151 | PASS |
| AC-3.11 | `G2G_VIDEO.detect_rate` | >= 0.98 | 1 | PASS |
| AC-3.12 | `G2G_VIDEO.spurious_events` | <= 0 | 0 | PASS |
| AC-3.5 | `STAIR.median_rel_abs_err` | <= 0.1 | 0.07971 | PASS |
| AC-3.8 | `STAIR.abs_median_bias` | <= 0.05 | 0.02244 | PASS |
| AC-3.6 | `STAIR.median_trials` | <= 80 | 80 | PASS |
| AC-4.1 | `SKETCH.template_acc` | >= 0.95 | 1 | PASS |
| AC-4.2 | `SKETCH.angle_mae_deg` | <= 3.0 | 0.7334 | PASS |
| AC-4.3 | `SKETCH.length_rel_mae` | <= 0.05 | 0.01332 | PASS |
| AC-4.4 | `SKETCH.unsupported_reject_rate` | >= 0.95 | 1 | PASS |
| AC-4.5 | `SKETCH.p95_latency_s` | <= 3.0 | 0.002395 | PASS |
| AC-5.1 | `PROJ.sim_reproj_mean_px` | <= 1.0 | 0.003878 | PASS |
| AC-5.2 | `PROJ.sim_static_registration_cm` | <= 1.0 | 0.001497 | PASS |
| AC-5.3 | `PROJ.sim_dynamic_lag_cm_at_3mps_pred` | <= 5.0 | 1.398 | PASS |
| AC-5.4 | `STUDY.replay_identical` | >= 1 | 1 | PASS |
| AC-5.5 | `STUDY.injected_delay_abs_err_ms_p95` | <= 9.0 | 7.714 | PASS |
| AC-5.8 | `APP_PROJ.marker_present_rate` | >= 0.95 | 1 | PASS |
| AC-5.9 | `APP_PROJ.marker_err_cm_p95` | <= 2.0 | 0.384 | PASS |
| AC-5.12 | `LOOP.off_rate` | <= 0.005 | 0.009031 | FAIL |
| AC-5.13 | `LOOP.marker_present_rate` | >= 0.97 | 0.9736 | PASS |
| AC-5.14 | `LOOP.max_gap_frames` | <= 1 | 2 | FAIL |
| AC-5.15 | `LOOP.ghost_frames` | <= 0 | 0 | PASS |
| AC-5.10 | `APP_G2G.same_frame_rate` | >= 1 | 1 | PASS |
| AC-5.11 | `APP_G2G.false_on_frames` | <= 0 | 0 | PASS |
| AC-5.6 | `APP.frames_ok` | >= 1 | 1 | PASS |
| AC-5.7 | `APP.p95_frame_ms` | <= 33.0 | 6.74 | SKIP_MACHINE(PASS) |
| AC-6.1 | `HW.proj_cam_reproj_mean_px` | <= 3.0 | — | PENDING_HW |
| AC-6.2 | `HW.g2g_latency_p95_ms` | <= 60.0 | — | PENDING_HW |
| AC-6.3 | `HW.g2g_latency_sd_ms` | <= 8.0 | — | PENDING_HW |
| AC-6.4 | `HW.real_median_err_cm` | <= 2.0 | — | PENDING_HW |
| AC-6.5 | `HW.walk_pos_rmse_cm` | <= 8.0 | — | PENDING_HW |
| AC-6.6 | `HW.autoscale_vs_tape_rel_err` | <= 0.02 | — | PENDING_HW |
| AC-6.7 | `HW.wildtrack3d_vs_manual_median_cm` | <= 5.0 | — | PENDING_HW |
| AC-6.8 | `HW.offplane_pendulum_period_rel_err` | <= 0.01 | — | PENDING_HW |

**65 pass, 2 fail, 0 missing, 3 skipped (not reference machine), 8 pending hardware.**
