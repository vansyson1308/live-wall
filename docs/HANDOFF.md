# HANDOFF: round 2 (2026-12-21/22)

Read this first, then `docs/PROGRESS.md` (what was tried, what is left). Round 1 is in the git history of this file.

## 1. Where things stand
- main 681c050: **62 PASS, 0 FAIL, 0 MISSING, 3 SKIP(PASS), 8 waiting for hardware** on seed 0, `--seed-start 2000` and `--seed-start 1000`. Every software gate of M1-M5 passes.
  On other seeds AC-1.10 fails on about one pair in eight (section 5).
- Round 2 closed the 12 gates that were open after your QC (D-020, D-021): depth from the ball size (#17), prediction over 60 ms (#18),
  a strip that refuses mirrored reads (#20), latency-test mode (#21), latency from a phone video (#23), the marker on the ball in projector
  pixels (#26). Rounds that moved no gate but make it sturdier or usable: the tracker (#22, #25, #28), warnings for bad films (#27), the runbook's
  commands (#29, #31) and a filming guide (#30).
- **Everything is simulated.** No real webcam, phone film or projector was available. Section 4 says what to check first on the hardware.
- `MILESTONE`, `reports/RATCHET.json` and the protected files are untouched; raising them is yours.

## 2. Gate table
VM with 4 Xeon cores at 2.3 GHz, one bench at a time. SKIP(PASS): a timing gate that passes here but counts only on the reference laptop.

| Gate | Metric | Threshold | seed 0 | seed 2000 | seed 1000 |
|---|---|---|---|---|---|
| AC-1.1 | `S1_clean.median_err_cm` | <= 0.5 | 0.1113 PASS | 0.1167 PASS | 0.1145 PASS |
| AC-1.2 | `S1_clean.p95_err_cm` | <= 1.5 | 0.2904 PASS | 0.3075 PASS | 0.2741 PASS |
| AC-1.3 | `S1_clean.availability` | >= 0.99 | 1 PASS | 1 PASS | 1 PASS |
| AC-1.4 | `S2_hard.median_err_cm` | <= 1.0 | 0.1934 PASS | 0.1672 PASS | 0.1709 PASS |
| AC-1.5 | `S2_hard.p95_err_cm` | <= 3.0 | 0.5454 PASS | 0.347 PASS | 0.4411 PASS |
| AC-1.6 | `S2_hard.availability` | >= 0.95 | 1 PASS | 1 PASS | 1 PASS |
| AC-1.7 | `S3_occlusion.availability` | >= 0.85 | 1 PASS | 1 PASS | 1 PASS |
| AC-1.8 | `S3_occlusion.max_loss_run` | <= 6 | 0 PASS | 0 PASS | 0 PASS |
| AC-1.9 | `S4_projector_feedback.false_lock_rate` | <= 0.01 | 0 PASS | 0 PASS | 0 PASS |
| AC-1.10 | `S4_projector_feedback.availability` | >= 0.95 | 1 PASS | 0.9833 PASS | 1 PASS |
| AC-1.11 | `S5_fast.availability` | >= 0.9 | 1 PASS | 1 PASS | 0.9792 PASS |
| AC-1.12 | `S5_fast.median_err_cm` | <= 1.5 | 0.2076 PASS | 0.2409 PASS | 0.2358 PASS |
| AC-1.13 | `ALL.false_lock_rate` | <= 0.01 | 0 PASS | 0 PASS | 0 PASS |
| AC-1.14 | `S3_occlusion.max_reacquire_frames` | <= 6 | 0 PASS | 0 PASS | 0 PASS |
| AC-2.1 | `S1_clean.phys_rel_err.g` | <= 0.02 | 0.001451 PASS | 0.001591 PASS | 0.002936 PASS |
| AC-2.2 | `S2_hard.phys_rel_err.g` | <= 0.04 | 0.001872 PASS | 0.002828 PASS | 0.01185 PASS |
| AC-2.3 | `S1_clean.phys_rel_err.half_period` | <= 0.01 | 0.000138 PASS | 0.0005577 PASS | 0.0009738 PASS |
| AC-2.4 | `S1_clean.phys_rel_err.a_along` | <= 0.03 | 0.001175 PASS | 0.0006977 PASS | 0.002302 PASS |
| AC-2.5 | `S1_clean.speed_rel_rmse` | <= 0.05 | 0.02938 PASS | 0.03061 PASS | 0.03662 PASS |
| AC-2.6 | `S2_hard.speed_rel_rmse` | <= 0.12 | 0.07081 PASS | 0.04267 PASS | 0.04422 PASS |
| AC-2.7 | `WALK.pos_rmse_cm` | <= 5.0 | 0.9555 PASS | 0.9555 PASS | 0.9555 PASS |
| AC-2.8 | `WALK.vel_rmse_mps` | <= 0.15 | 0.1013 PASS | 0.1013 PASS | 0.1013 PASS |
| AC-2.9 | `SCALE.R1.median_rel_err` | <= 0.01 | 0.004554 PASS | 0.004723 PASS | 0.004465 PASS |
| AC-2.10 | `SCALE.R1.p95_rel_err_accepted` | <= 0.025 | 0.01583 PASS | 0.01592 PASS | 0.01647 PASS |
| AC-2.11 | `SCALE.R1.refuse_rate` | <= 0.02 | 0 PASS | 0.0025 PASS | 0 PASS |
| AC-2.12 | `SCALE.R1.coverage95` | >= 0.9 | 0.9875 PASS | 0.995 PASS | 0.9925 PASS |
| AC-2.13 | `SCALE.R2.p95_rel_err_accepted` | <= 0.05 | 0.01661 PASS | 0.02127 PASS | 0.01973 PASS |
| AC-2.14 | `SCALE.R2.refuse_rate` | <= 0.1 | 0.0225 PASS | 0.0275 PASS | 0.02 PASS |
| AC-2.15 | `SCALE.R2.coverage95` | >= 0.88 | 0.9821 PASS | 0.9871 PASS | 0.9847 PASS |
| AC-2.21 | `SCALE.R3.honest_rate` | >= 0.9 | 1 PASS | 1 PASS | 1 PASS |
| AC-2.22 | `SCALE.R4.refuse_rate` | >= 0.95 | 0.975 PASS | 0.995 PASS | 0.99 PASS |
| AC-2.16 | `OFFPLANE.O12.pos3d_rmse_cm` | <= 6.0 | 4.175 PASS | 4.406 PASS | 3.765 PASS |
| AC-2.17 | `OFFPLANE.O12.g_rel_err` | <= 0.1 | 0.07395 PASS | 0.09388 PASS | 0.03849 PASS |
| AC-2.18 | `OFFPLANE.O12.speed_scale_err` | <= 0.12 | 0.06788 PASS | 0.07938 PASS | 0.07245 PASS |
| AC-2.19 | `OFFPLANE.flag_acc` | >= 0.95 | 1 PASS | 1 PASS | 0.9861 PASS |
| AC-2.20 | `OFFPLANE.O3.g_rel_err` | <= 0.02 | 0.005382 PASS | 0.005387 PASS | 0.005181 PASS |
| AC-2.23 | `OFFPLANE.O3.speed_scale_err` | <= 0.03 | 0.01045 PASS | 0.01913 PASS | 0.01051 PASS |
| AC-3.1 | `LATENCY.total.p95` | <= 25.0 | 11.66 SKIP(PASS) | 10.09 SKIP(PASS) | 11.1 SKIP(PASS) |
| AC-3.2 | `LATENCY.total.jitter_sd` | <= 5.0 | 2.454 SKIP(PASS) | 2.224 SKIP(PASS) | 2.306 SKIP(PASS) |
| AC-3.3 | `G2G.per_event_p95_abs_err_ms` | <= 4.2 | 0.6628 PASS | 0.6628 PASS | 0.6628 PASS |
| AC-3.4 | `G2G.barcode_decode_rate` | >= 0.995 | 1 PASS | 1 PASS | 1 PASS |
| AC-3.7 | `G2G.blend_wrong_rate` | <= 0.0 | 0 PASS | 0 PASS | 0 PASS |
| AC-3.9 | `G2G.reversed_reject_rate` | >= 0.99 | 1 PASS | 1 PASS | 1 PASS |
| AC-3.10 | `G2G_VIDEO.per_event_p95_abs_err_ms` | <= 2.0 | 0.06151 PASS | 0.08147 PASS | 0.05167 PASS |
| AC-3.11 | `G2G_VIDEO.detect_rate` | >= 0.98 | 1 PASS | 1 PASS | 1 PASS |
| AC-3.12 | `G2G_VIDEO.spurious_events` | <= 0 | 0 PASS | 0 PASS | 0 PASS |
| AC-3.5 | `STAIR.median_rel_abs_err` | <= 0.1 | 0.07971 PASS | 0.07971 PASS | 0.07971 PASS |
| AC-3.8 | `STAIR.abs_median_bias` | <= 0.05 | 0.02244 PASS | 0.02244 PASS | 0.02244 PASS |
| AC-3.6 | `STAIR.median_trials` | <= 80 | 80 PASS | 80 PASS | 80 PASS |
| AC-4.1 | `SKETCH.template_acc` | >= 0.95 | 1 PASS | 1 PASS | 1 PASS |
| AC-4.2 | `SKETCH.angle_mae_deg` | <= 3.0 | 0.7334 PASS | 0.7895 PASS | 0.7244 PASS |
| AC-4.3 | `SKETCH.length_rel_mae` | <= 0.05 | 0.01332 PASS | 0.01412 PASS | 0.01264 PASS |
| AC-4.4 | `SKETCH.unsupported_reject_rate` | >= 0.95 | 1 PASS | 1 PASS | 1 PASS |
| AC-4.5 | `SKETCH.p95_latency_s` | <= 3.0 | 0.004095 PASS | 0.003096 PASS | 0.003344 PASS |
| AC-5.1 | `PROJ.sim_reproj_mean_px` | <= 1.0 | 0.003885 PASS | 0.00154 PASS | 0.001961 PASS |
| AC-5.2 | `PROJ.sim_static_registration_cm` | <= 1.0 | 0.0015 PASS | 0.0005122 PASS | 0.0007652 PASS |
| AC-5.3 | `PROJ.sim_dynamic_lag_cm_at_3mps_pred` | <= 5.0 | 1.398 PASS | 1.079 PASS | 1.119 PASS |
| AC-5.4 | `STUDY.replay_identical` | >= 1 | 1 PASS | 1 PASS | 1 PASS |
| AC-5.5 | `STUDY.injected_delay_abs_err_ms_p95` | <= 9.0 | 7.714 PASS | 8.15 PASS | 8.153 PASS |
| AC-5.8 | `APP_PROJ.marker_present_rate` | >= 0.95 | 1 PASS | 1 PASS | 0.9919 PASS |
| AC-5.9 | `APP_PROJ.marker_err_cm_p95` | <= 2.0 | 0.384 PASS | 0.42 PASS | 0.5776 PASS |
| AC-5.10 | `APP_G2G.same_frame_rate` | >= 1 | 1 PASS | 1 PASS | 1 PASS |
| AC-5.11 | `APP_G2G.false_on_frames` | <= 0 | 0 PASS | 0 PASS | 0 PASS |
| AC-5.6 | `APP.frames_ok` | >= 1 | 1 PASS | 1 PASS | 1 PASS |
| AC-5.7 | `APP.p95_frame_ms` | <= 33.0 | 4.583 SKIP(PASS) | 4.533 SKIP(PASS) | 6.255 SKIP(PASS) |

The 8 gates of M6 (AC-6.1 to AC-6.8) need the hardware. **The first session can settle only AC-6.1, 6.2 and 6.3.** For AC-6.4 the app does not record the
ball's positions yet, so there is nothing to compare with a film of the throws; AC-6.5 to 6.8 have no command.

## 3. Demo on a laptop webcam
```bash
pip install -e ".[dev]"
```
```bash
pip uninstall -y opencv-python-headless
```
```bash
pip install opencv-python
```
```bash
python -m livewall app --webcam 0
```
- The second and third command are needed because the project installs the headless OpenCV, which cannot open windows. The commands of section 4 need
  them too; `docs/HARDWARE_RUNBOOK.md` does not say so.
- Keys: **q** or **Esc** quit, **m** changes the mode, **h** latency display, **f** full screen.
- Without `--calib` the scale is a guess (the picture is taken as a wall 4 m wide, `--wall-width-m`) and the picture says UNCALIBRATED.
- A later `pip install -e .` can bring the headless OpenCV back; then repeat the two lines.
- Check speed and picture size without a window: `python -m livewall app --webcam 0 --headless --max-frames 300`.
- The app writes no pictures and no video to disk.

## 4. First session with a projector
Follow `docs/HARDWARE_RUNBOOK.md`. The commands it names exist now:

1. Where the camera is and how the projector sees the wall. You click the four tape marks (3 x 1.5 m), **bottom left first**, then bottom right, top
   right, top left. Marks at another distance: `--marks-m W,H`. Clicks that start at another corner are refused. If your order was right and is refused
   all the same, put the camera upright and nearer the middle.
   It prints the reprojection error in projector pixels (AC-6.1, at most 3) and the size the projected picture must have: check that size with the tape.
   The pixel error says nothing about the metres. For those run step 4, hold the ball at one or two other measured points, for example the middle of the
   rectangle, and read `at x … m, y … m` in the laptop window; 0,0 is the bottom left mark.
```bash
python -m livewall calibrate --out room.json --display 1
```
2. The latency test. Press the button on the LED at least 50 times and film LED and wall with a phone at 240 fps.
```bash
python -m livewall app --g2g --display 1 --log presses.json
```
3. The latency from the phone's film. `--presses` is the number of presses you counted.
```bash
python -m livewall g2g --video film.mp4 --presses 50 --log presses.json
```
4. The marker on the ball: for looking and for checking the metres, it settles no gate. Put the median from step 3 in place of 60.
```bash
python -m livewall app --projector room.json --display 1 --motion-to-photon-ms 60
```

- `--display 1` is the second screen of the desktop. If the picture lands on the wrong one, use `--display-pos=X,Y` (with the `=`, or a negative
  number is refused). On a Mac the program cannot find the
  screens, so it needs `--display-pos` from the start.
- With another webcam than the first one add `--webcam 1` to steps 1 and 2. Step 4 takes it from `room.json`.
- Learning our light takes about a second: nobody in front of the wall until it says "our light: learnt". When the room light changes, empty the
  wall and press **l**. If it says "not seen by the camera", check that the projector is on and the room is not too bright, then press **l** again. If
  it says "not learnt", the delay is probably wrong: quit and start again with the measured `--motion-to-photon-ms`.
- The app warns when the marker flickers, which catches only some wrong delays: no warning does not mean that the delay is right.
- `docs/LATENCY_MEASUREMENT.md` has the filming steps for 2 and 3, and what each message means.
- The projector's own settings (game mode, input, keystone) are part of the delay: film in the mode in which the marker will run. After a change of
  keystone or picture size calibrate again.
- **If the marker trails behind thrown balls,** look for a wrong measurement first (the guide lists the causes). Only when all are excluded try up to
  17 ms more, for the marker only: AC-6.2 and AC-6.3 are judged by the film.

What to look at first, because it could not be tried here:
1. Whether the picture lands on the right display and really fills it (Windows and Linux find the displays in different ways).
2. Whether the camera delivers 60 fps at 1280x720, and whether the laptop keeps up. A computer slower than the camera shows old pictures, and the
   latency test cannot see that delay because no tracker runs in it. The margin is small: at 1280x720 one run on this VM needed about 15 ms per picture,
   decoding included, of the 16.7 ms there are at 60 fps. A warning catches some cases, so read the rate in the laptop window. If it drops, add
   `--width 960 --height 540` to steps 1, 2 and 4.
3. The real delay from motion to light. **Measure it before you judge the marker**; 60 ms is only the default. In the simulation a setting that is
   10 ms too short shows a nearly still ball's marker in 87 % of the frames instead of 98 % and makes it shake by up to 5 cm; 10 ms too long costs
   thrown balls between 1 % and 20 % of their markers.

Changes I propose for the runbook (your file, not edited):
- **Room light:** section 0 says to dim the lights. Better in the simulation: with a white picture the wall looks about twice as bright as with the
  projector covered (our light = 1 to 1.5 times the room light). With more, from about 2 times on, the ball is lost now and then (a resting ball was shown
  in 78 % of the frames at 2 times and 65 % at 3 times, in another simulation in about half at 3 times). With less, the marker of a slow roll jumps more
  often (section 5).
- **Step 2:** `calibrate` asks for clicks on the four tape marks. They fix the metres, so the registration error must be measured at one or two
  **other** points, for example the middle.
- **Step 2.4 (AC-6.6)** cannot be done yet: nothing finds the A4 sheets in a picture.
- **Step 3:** link `docs/LATENCY_MEASUREMENT.md`; at least 50 presses instead of 40, at uneven intervals, with the wall dark for 0.3 s in between; use
  `--log` and `--presses`. Keep the button on wires away from the LED: a finger that brightens the LED region one webcam frame early makes the latency
  one frame too short (16.7 ms at 60 fps), and the app says `ok`. Film at 240 fps in SDR and use the original file.
- **Before step 0:** the OpenCV with windows (the two pip lines of section 3).

## 5. Known limits
**Marker on the ball (#26)**
- **The marker jumps off the ball now and then, and no gate shows it (Q-17).** Its light on part of the ball pulls the measured centre towards it, and the
  next marker follows. Share of the markers shown that are more than 1.5 cm off, in 12 simulated rooms (worst 19 cm):

  | projector light compared with the room light | slow roll | ball at rest |
  |---|---|---|
  | 0.25 | 9.4 % | 2.7 % |
  | 0.5 | 6.9 % | 2.9 % |
  | 1.0 | 1.6 % | 4.7 % |
  | 1.5 | 0.7 % | 3.2 % |

  At rest it happens in 3-5 of the 12 rooms, mostly in the same two, and the light level does not help. A change of the prediction helped in one simulator and not in the other, so I did not merge it. The cause is in
  the tracker; it is the first thing for the next round (PROGRESS.md).
- On a ball at rest the marker blinks for about 33 ms once a second (67 ms at 30 fps). The camera cannot tell the ball from our own light on it,
  so the wall goes dark for two frames to look. Without this rule a marker could stay on an empty wall for good in three situations: room light
  lowered after the start, a wall of the ball's colour, a wrong delay. Now at most 1.2 s in those and about 0.1 s otherwise (144 clips).
- Learn the light again after the room light has changed.
- Thrown balls with bounces: 95 % of the markers within about 15 cm (8 cm if the camera did not see our light). A bounce cannot be predicted 60 ms
  ahead, and our own light adds the rest. The gate's 2 cm hold for its own scenes.
- When the room gets 30 % brighter than it was while our light was learnt, and the wall is overexposed in the camera picture, 40 % of the markers are lost.

**Latency (#21, #23)**
- The latency-test mode runs no tracker, so AC-6.2 measured with it leaves out the tracking time (5 ms median and 12 ms p95 for
  the whole chain in the bench, with pictures of 960x540).
- A slow webcam makes the median too long, by up to about 8 ms at 30 fps and 20 ms at 15 fps (simulated). Measure with the webcam at 60 fps.
- With a DLP projector (colour wheel) the result can read 2-3 ms too short, and nothing in the film shows it. Treat a p95 of 56-60 ms as undecided.
- Presses without an answer or with lost frames are not in the p95. They are counted and listed. A press the film does not show can only be found
  by counting.
- Presses are written to the `--log` file when the app ends. If it is killed, or the disk is full at that moment, they are lost.
- HDR films (HLG, PQ) are refused when the file says so in its colour tag. Without a tag the tool cannot know: film in SDR.

**Tracking**
- If the tracker first locks onto another round object, it comes back to the real ball about 6 frames later than before #25, in exchange for far fewer
  wrong takeovers (8 of 222 clips instead of 129).
- Large red posters: the ball is seen in 0-27 % of the frames in front of them.
- **The bench has no second ball-like object, no net and no hand that takes the ball away, so it does not see these:**
  - a hand that picks the ball up under our light is taken for the ball (607 frames in 80 clips, a false speed in 21);
  - a larger disc that slides over a held ball under our light gives a false speed in 30 of 40 clips;
  - a ball that comes back cut by the picture's edge under our light is measured in about half of the frames.
- The best next step for these is to give the tracker the ball's radius from the wall calibration; PROGRESS.md says what to measure first.
- **Other seeds: expect a tracking gate to fail now and then.** Each of these gates takes the worst clip, so one bad clip fails it. Two samples of 20
  seed pairs that nobody had used, all failures the same with the code before this round:

  | seeds | what ran | pairs that fail | gates |
  |---|---|---|---|
  | 83000-83038 | all tracking suites | 2, and 2 more have no value for AC-2.3 | AC-2.6 on both, AC-1.13 on one (0.0104, limit 0.01) |
  | 4000-4038 | S3 and S4 only | 5 on AC-1.10, one of them also on AC-1.7 and AC-1.8 | AC-1.10 down to 0.78, AC-1.7 0.82, AC-1.8 7 |

  - AC-1.10: the ball rests under our own light from the first frames, on wall never seen without it. Nothing is shown for 4-12 frames, never a wrong place.
    You answered this case in D-020 with "the 0.95 threshold already absorbs it"; with the worst clip counting it does not (Q-18).
  - AC-1.7 and AC-1.8: a pendulum that starts half hidden behind the arm is not shown for its first 6 frames.
  - AC-2.6: one bad frame in one clip (the ball over a hand-coloured patch, the ball half over an orange poster).
  - AC-2.3: the simulated pendulum is too short to measure on about 9 % of all seed pairs, a gap in the referee (Q-16).

**Depth (#17)**
- Not used by the app yet. A ball radius that is 3 % off shows a ball on the wall as 7 cm in front of it, and memory grows without a bound.

## 6. Rules: one thing to know
`livewall/feasibility.py` holds reference solutions (D-009), so builders must not read it. Four commands of the builder of #29 also ran over it, because
they used the pattern `livewall/*.py`. They printed its number of lines (837) and the lengths of 17 lines, no content. The builder reported it, and the file was
then taken out of its working copy.

## 7. Open questions for you
| | Question | My proposal |
|---|---|---|
| 1 | Is a visible blink (once a second) on a resting ball acceptable for the study? | Yes for the demo. For the study, compare conditions that all blink alike. |
| 2 | Does the runbook change as proposed in section 4? | Yes, before the first session. |
| 3 | CI runs twice for every push (push and pull request). | Run it on pull requests and on main only; it halves the minutes. |
| 4 | The repository is public and has no licence file. | Choose a licence, or make it private again after the round. |
| 5 | Should the bench get a suite in which the camera sees our own marker (Q-17), and one with a second ball-like object, a net and a hand that takes the ball (Q-15)? | Yes, the marker first: these are the largest gaps between "all gates pass" and a real room. |
| 6 | AC-1.10 fails on about one seed pair in eight, because it takes the worst clip (Q-18). Keep it so? | Count the share of clips, or leave out frames in which nothing tells the ball from our light. |
| 7 | AC-2.3 has no value on about 9 % of the seed pairs, whatever the system does (Q-16). | Make the pendulum clips longer. |
| 8 | 28 merged or closed branches are still on GitHub; I am not allowed to delete them. | Delete the ones listed below. Keep `wsE/marker-own-light` (not merged, for the next round). |

Branches to delete: `qc/referee-round2`, `wsA/first-view-size`, `wsA/offscreen-crash`, `wsA/pin-part-limits`, `wsA/projector-residual`, `wsA/robust-init`, `wsA/still-ball`, `wsB/depth-from-size`, `wsB/heel-walk`, `wsB/live-velocity`, `wsB/mage-scale`, `wsB/planar-flag`, `wsC/barcode-locator`, `wsC/docs-latency`, `wsC/onset-extrapolation`, `wsC/phone-video`, `wsC/staircase-reversals`, `wsC/strip-orientation`, `wsC/study-runner`, `wsC/video-warnings`, `wsD/stroke-templates`, `wsE/calibrate-corner-order`, `wsE/demo-app`, `wsE/g2g-responder`, `wsE/hardware-commands`, `wsE/normalised-calibration`, `wsE/predictor`, `wsE/projector-renderer`.
