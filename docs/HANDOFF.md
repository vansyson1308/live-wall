# HANDOFF: round 3 (2026-12-22/23)

Read this first, then `docs/PROGRESS.md` (what was tried, what is left). Rounds 1 and 2 are in the git history of this file.

## 1. Where things stand
- main 6b6bcfb: **67 PASS, 0 FAIL, 0 MISSING, 3 SKIP(PASS), 8 waiting for hardware** on seed 0 and on `--seed-start 2000`. Every software gate of M1–M5 passes, the four of D-022
  (AC-5.12 to 5.15) included. CI also passes on its hidden seeds (`--seed-start 1000`).
- On 20 unseen seed sets everything holds by your sign-off rule except **AC-1.8: 9 of 10 on the first list, 8 of 10 on the second** (section 2, Q-25). You accepted this for now on 2026-12-23.
- Round 3 did your backlog of D-022: the marker is a ring that leaves the ball unlit (#36), bounded memory for the depth (#34), `scale-check` for the metres of
  the wall (#35), the position log (#37), the ball's radius for the tracker (#38). One more came out of the unseen seeds: the ball is lost less often where a hand or a poster touches it (#39, AC-2.6).
- **Everything is simulated.** No real webcam, phone film or projector was available.
- These parts pass their gates but are not in the app yet: walk mode (key m shows only a notice), sketch to simulation, the study runner, depth.
- `MILESTONE` (M4), `reports/RATCHET.json` and the protected files are untouched; raising them is yours.

## 2. Gate table
VM with 4 Xeon cores at 2.1 GHz, one bench at a time, `python -m livewall bench` as it is. SKIP(PASS): a timing gate that passes here but counts only on the reference laptop.

| Gate | Metric | Threshold | seed 0 | seed 2000 |
|---|---|---|---|---|
| AC-1.1 | `S1_clean.median_err_cm` | <= 0.5 | 0.1118 PASS | 0.1162 PASS |
| AC-1.2 | `S1_clean.p95_err_cm` | <= 1.5 | 0.288 PASS | 0.3088 PASS |
| AC-1.3 | `S1_clean.availability` | >= 0.99 | 1 PASS | 1 PASS |
| AC-1.4 | `S2_hard.median_err_cm` | <= 1.0 | 0.1895 PASS | 0.1645 PASS |
| AC-1.5 | `S2_hard.p95_err_cm` | <= 3.0 | 0.5275 PASS | 0.3456 PASS |
| AC-1.6 | `S2_hard.availability` | >= 0.95 | 1 PASS | 1 PASS |
| AC-1.7 | `S3_occlusion.availability` | >= 0.85 | 1 PASS | 1 PASS |
| AC-1.8 | `S3_occlusion.max_loss_run` | <= 6 | 0 PASS | 0 PASS |
| AC-1.9 | `S4_projector_feedback.false_lock_rate` | <= 0.01 | 0 PASS | 0 PASS |
| AC-1.10 | `S4_projector_feedback.availability_pooled` | >= 0.97 | 1 PASS | 0.9986 PASS |
| AC-1.15 | `S4_projector_feedback.availability` | >= 0.7 | 1 PASS | 0.9833 PASS |
| AC-1.11 | `S5_fast.availability` | >= 0.9 | 1 PASS | 1 PASS |
| AC-1.12 | `S5_fast.median_err_cm` | <= 1.5 | 0.2076 PASS | 0.2409 PASS |
| AC-1.13 | `ALL.false_lock_rate` | <= 0.01 | 0 PASS | 0 PASS |
| AC-1.14 | `S3_occlusion.max_reacquire_frames` | <= 6 | 0 PASS | 0 PASS |
| AC-2.1 | `S1_clean.phys_rel_err.g` | <= 0.02 | 0.001451 PASS | 0.001591 PASS |
| AC-2.2 | `S2_hard.phys_rel_err.g` | <= 0.04 | 0.001872 PASS | 0.002828 PASS |
| AC-2.3 | `S1_clean.phys_rel_err.half_period` | <= 0.01 | 0.000318 PASS | 0.0005577 PASS |
| AC-2.4 | `S1_clean.phys_rel_err.a_along` | <= 0.03 | 0.001175 PASS | 0.0006977 PASS |
| AC-2.5 | `S1_clean.speed_rel_rmse` | <= 0.05 | 0.03104 PASS | 0.03222 PASS |
| AC-2.6 | `S2_hard.speed_rel_rmse` | <= 0.12 | 0.07049 PASS | 0.04497 PASS |
| AC-2.7 | `WALK.pos_rmse_cm` | <= 5.0 | 0.9555 PASS | 0.9555 PASS |
| AC-2.8 | `WALK.vel_rmse_mps` | <= 0.15 | 0.1013 PASS | 0.1013 PASS |
| AC-2.9 | `SCALE.R1.median_rel_err` | <= 0.01 | 0.004554 PASS | 0.004723 PASS |
| AC-2.10 | `SCALE.R1.p95_rel_err_accepted` | <= 0.025 | 0.01583 PASS | 0.01592 PASS |
| AC-2.11 | `SCALE.R1.refuse_rate` | <= 0.02 | 0 PASS | 0.0025 PASS |
| AC-2.12 | `SCALE.R1.coverage95` | >= 0.9 | 0.9875 PASS | 0.995 PASS |
| AC-2.13 | `SCALE.R2.p95_rel_err_accepted` | <= 0.05 | 0.01661 PASS | 0.02127 PASS |
| AC-2.14 | `SCALE.R2.refuse_rate` | <= 0.1 | 0.0225 PASS | 0.0275 PASS |
| AC-2.15 | `SCALE.R2.coverage95` | >= 0.88 | 0.9821 PASS | 0.9871 PASS |
| AC-2.21 | `SCALE.R3.honest_rate` | >= 0.9 | 1 PASS | 1 PASS |
| AC-2.22 | `SCALE.R4.refuse_rate` | >= 0.95 | 0.975 PASS | 0.995 PASS |
| AC-2.16 | `OFFPLANE.O12.pos3d_rmse_cm` | <= 6.0 | 4.175 PASS | 4.406 PASS |
| AC-2.17 | `OFFPLANE.O12.g_rel_err` | <= 0.1 | 0.07395 PASS | 0.09388 PASS |
| AC-2.18 | `OFFPLANE.O12.speed_scale_err` | <= 0.12 | 0.06788 PASS | 0.07938 PASS |
| AC-2.19 | `OFFPLANE.flag_acc` | >= 0.95 | 1 PASS | 1 PASS |
| AC-2.20 | `OFFPLANE.O3.g_rel_err` | <= 0.02 | 0.005382 PASS | 0.005387 PASS |
| AC-2.23 | `OFFPLANE.O3.speed_scale_err` | <= 0.03 | 0.01045 PASS | 0.01913 PASS |
| AC-3.1 | `LATENCY.total.p95` | <= 25.0 | 13.1 SKIP(PASS) | 11.99 SKIP(PASS) |
| AC-3.2 | `LATENCY.total.jitter_sd` | <= 5.0 | 2.939 SKIP(PASS) | 2.778 SKIP(PASS) |
| AC-3.3 | `G2G.per_event_p95_abs_err_ms` | <= 4.2 | 0.6628 PASS | 0.6628 PASS |
| AC-3.4 | `G2G.barcode_decode_rate` | >= 0.995 | 1 PASS | 1 PASS |
| AC-3.7 | `G2G.blend_wrong_rate` | <= 0.0 | 0 PASS | 0 PASS |
| AC-3.9 | `G2G.reversed_reject_rate` | >= 0.99 | 1 PASS | 1 PASS |
| AC-3.10 | `G2G_VIDEO.per_event_p95_abs_err_ms` | <= 2.0 | 0.06151 PASS | 0.08147 PASS |
| AC-3.11 | `G2G_VIDEO.detect_rate` | >= 0.98 | 1 PASS | 1 PASS |
| AC-3.12 | `G2G_VIDEO.spurious_events` | <= 0 | 0 PASS | 0 PASS |
| AC-3.5 | `STAIR.median_rel_abs_err` | <= 0.1 | 0.07971 PASS | 0.07971 PASS |
| AC-3.8 | `STAIR.abs_median_bias` | <= 0.05 | 0.02244 PASS | 0.02244 PASS |
| AC-3.6 | `STAIR.median_trials` | <= 80 | 80 PASS | 80 PASS |
| AC-4.1 | `SKETCH.template_acc` | >= 0.95 | 1 PASS | 1 PASS |
| AC-4.2 | `SKETCH.angle_mae_deg` | <= 3.0 | 0.7334 PASS | 0.7895 PASS |
| AC-4.3 | `SKETCH.length_rel_mae` | <= 0.05 | 0.01332 PASS | 0.01412 PASS |
| AC-4.4 | `SKETCH.unsupported_reject_rate` | >= 0.95 | 1 PASS | 1 PASS |
| AC-4.5 | `SKETCH.p95_latency_s` | <= 3.0 | 0.004414 PASS | 0.003143 PASS |
| AC-5.1 | `PROJ.sim_reproj_mean_px` | <= 1.0 | 0.003885 PASS | 0.00154 PASS |
| AC-5.2 | `PROJ.sim_static_registration_cm` | <= 1.0 | 0.0015 PASS | 0.0005122 PASS |
| AC-5.3 | `PROJ.sim_dynamic_lag_cm_at_3mps_pred` | <= 5.0 | 1.398 PASS | 1.079 PASS |
| AC-5.4 | `STUDY.replay_identical` | >= 1 | 1 PASS | 1 PASS |
| AC-5.5 | `STUDY.injected_delay_abs_err_ms_p95` | <= 9.0 | 7.714 PASS | 8.15 PASS |
| AC-5.8 | `APP_PROJ.marker_present_rate` | >= 0.95 | 1 PASS | 1 PASS |
| AC-5.9 | `APP_PROJ.marker_err_cm_p95` | <= 2.0 | 0.3907 PASS | 0.4887 PASS |
| AC-5.12 | `LOOP.off_rate` | <= 0.005 | 0 PASS | 0 PASS |
| AC-5.13 | `LOOP.marker_present_rate` | >= 0.97 | 1 PASS | 1 PASS |
| AC-5.14 | `LOOP.max_gap_frames` | <= 1 | 0 PASS | 0 PASS |
| AC-5.15 | `LOOP.ghost_frames` | <= 0 | 0 PASS | 0 PASS |
| AC-5.10 | `APP_G2G.same_frame_rate` | >= 1 | 1 PASS | 1 PASS |
| AC-5.11 | `APP_G2G.false_on_frames` | <= 0 | 0 PASS | 0 PASS |
| AC-5.6 | `APP.frames_ok` | >= 1 | 1 PASS | 1 PASS |
| AC-5.7 | `APP.p95_frame_ms` | <= 33.0 | 7.591 SKIP(PASS) | 5.478 SKIP(PASS) |

The 8 gates of M6 (AC-6.1 to 6.8) need the hardware. There are commands now for AC-6.2, 6.3, 6.4 (the log, and `compare` for the film) and 6.6.
AC-6.5, 6.7 and 6.8 have none. For AC-6.1 there is a diagnostic, `dot-check`, not a result: which pixels and points count is open (Q-26). Proposed for `HARDWARE_RUNBOOK.md`,
section 2, step 1 (the owner's file), instead of "AC-6.1: reprojection error ≤ 3 px": "`calibrate` refuses a bad fit by itself. Then `python -m livewall dot-check --calib room.json --display 1`
says how far light lands from where the calibration expects it (a diagnostic until Q-26 is answered)."

### Unseen seeds (your sign-off rule: seed 0 and at least 9 of 10 unseen sets; AC-1.9 and AC-5.15 on every set)
Two lists of ten seed starts, drawn at random and written down before any look; the whole bench ran on all 20 with main 6b6bcfb. Nobody tuned on the
second list. #39 was built after a look at two sets of the first (1398914, 1742638), so the 10 of 10 of the first list for AC-2.6 is not an unseen result.

| Gate | First list | Second list | Sets that fail |
|---|---|---|---|
| AC-1.9, AC-5.15 (must hold on every set) | 10 of 10 | 10 of 10 | none: 0 on all 20 |
| **AC-1.8** `S3_occlusion.max_loss_run` <= 6 | 9 of 10 | **8 of 10** | 1742638, 1532378, 1700110: 7 frames each |
| AC-1.7 `S3_occlusion.availability` >= 0.85 | 9 of 10 | 9 of 10 | 1742638: 0.682, 1532378: 0.774 |
| AC-1.6 `S2_hard.availability` >= 0.95 | 9 of 10 | 10 of 10 | 1717890: 0.859 |
| AC-2.23 `OFFPLANE.O3.speed_scale_err` <= 0.03 | 9 of 10 | 10 of 10 | 1772048: 0.0503 |
| AC-2.6 `S2_hard.speed_rel_rmse` <= 0.12 | 10 of 10 (8 before #39) | 10 of 10 | none; on other seeds 2 of 100 (builder) and 5 of 120 (qc) still fail |
| all other software gates | 10 of 10 | 10 of 10 | none |

15 of the 20 sets pass every gate. The timing gates passed on all 20 with two benches running side by side.

**AC-1.8** is not new: the same clips fail with the same values on the main before this round (d7ef42f). In all three a pendulum hangs almost entirely behind the arm and shows about half of itself for a few frames, 7 are missed and 6
are allowed. On 100 other sets (962000–962199, pendulum clips only) 1 fails. Accepted for now by you on 2026-12-23; numbers in Q-25.

## 3. Demo on a laptop webcam
```bash
pip install -e ".[dev]"
```
```bash
pip uninstall -y opencv-python opencv-python-headless
```
```bash
pip install opencv-python
```
```bash
python -m livewall app --webcam 0
```
- The second and third command are needed because the project installs the headless OpenCV, which cannot open windows. After every later `pip install -e .` run both again,
  exactly as written. Both packages must be removed: they share their files, and with only the headless one removed `cv2` is left broken (the last HANDOFF had it wrong).
  The app's own message still names only the headless one: follow the lines here.
- Keys: **q** or **Esc** quit, **m** changes the mode, **h** latency display, **f** full screen.
- Without `--calib` the scale is a guess (the picture is taken as a wall 4 m wide, `--wall-width-m`) and the picture says UNCALIBRATED.
- Check speed and picture size without a window: `python -m livewall app --webcam 0 --headless --max-frames 300`.
- The app writes no pictures and no video to disk.

## 4. With a projector (the runbook has all of this since D-023)
Follow `docs/HARDWARE_RUNBOOK.md`. In short:

**First find the number of the USB webcam.** On a laptop with a camera of its own it is usually 1, not 0. Then add `--webcam 1` in step 1 and to `app --g2g` in step 3, not to `g2g --video`; steps 2 and 4 take it from `room.json`.

1. **Calibrate.** Click the four tape marks (3 x 1.5 m), bottom left first, then bottom right, top right, top left. Other distances: `--marks-m W,H`.
```bash
python -m livewall calibrate --out room.json --display 1
```
2. **Check the metres** (new). Tape 4 plain white A4 sheets flat on the wall, one near each mark, half lying and half upright, tape only at the corners, no plastic
   sleeve. The yellow crosses must lie on the tape marks; if not, the camera has moved: calibrate again. Click the 4 corners of every sheet, in any order; a green
   outline means that the edges of the paper were found. Enter ends. It answers OK, NOT OK, CHECK THE MARKS or CANNOT TELL and says what to do. "Overexposed": cover the
   projector's lens and light the whole room.
```bash
python -m livewall scale-check --calib room.json --display 1
```
3. **Measure the delay.** Press the LED's button at least 50 times and film LED and wall with a phone at 240 fps (`docs/LATENCY_MEASUREMENT.md`). `--presses` is the
   number of presses you counted.
```bash
python -m livewall app --g2g --display 1 --log presses.json
```
```bash
python -m livewall g2g --video film.mp4 --presses 50 --log presses.json
```
   A second run writes over `presses.json`: give every run its own name.
4. **The marker on the ball**, with the median of step 3 in place of 60, and a file for the positions. Every start needs a new file name; an old log is not overwritten.
```bash
python -m livewall app --projector room.json --display 1 --motion-to-photon-ms 60 --log-positions roll.csv
```

- The marker is a green ring round the ball; the ball inside it stays dark. Nothing has to be learnt, the ring does not blink, key l is gone.
- **Swing the ball evenly first.** If the ring trails behind it the delay is set too short, if it runs ahead too long. The app does not warn of a wrong delay.
- "Too much of the ball's colour here": something orange, yellow, red or wooden is behind the ball, or an open palm, or the ball is far in front of the wall. Hold the ball in the fingers.
- `--display 1` is the second screen. If the picture lands on the wrong one: `--display-pos=X,Y` (with the `=`). On a Mac always, because the program cannot find
  the screens there.
- The projector's own settings (game mode, input, keystone) are part of the delay: film in the mode in which the marker will run. After a change of keystone or
  picture size calibrate again.

What to look at first, because it could not be tried here:
1. Whether the picture lands on the right display and fills it.
2. Whether the camera delivers 60 fps at 1280x720 and the laptop keeps up (`--headless` line of section 3, with the number of the USB webcam). Below 55 fps add
   `--width 960 --height 540` to every command that opens the webcam, not to `g2g --video`.
3. The real delay from motion to light, before you judge the marker.

## 5. Comparing the position log with a film (AC-6.4)
The log has one row per camera picture: time, measured position, status, the marker's position and the time it is for. A film has another clock, so one time offset per
film has to be found, and how it is found decides whether the result is honest: fitted on the smallest distance, a log that is 3 cm off reads 0.4 cm on a one-way roll.

**Steps 5 to 7 need a script that is not in the repository (Q-23).** In the session record films and logs as in steps 1 to 4; the evaluation can follow later.

1. Phone right next to the webcam (within 10 cm), on a tripod, 240 fps, the four corner marks in view. 50 cm to the side adds about 1.7 cm for a ball 10 cm in front of the wall.
2. One start of the app, one log and one film (under 1 minute) per kind of motion. In every film the ball must also **turn back or fly**: there and back, a pendulum or a throw.
3. In **every** log (every start of the app) make the computer very busy for a second once. Then look, in that log, at the column `waited_for_picture_ms`: its smallest value must be below a quarter
   of its median. If it is not, although the computer was busy, the log cannot be used: calibrate with a smaller picture and repeat. If it is, leave out every row in which the column is empty or below half of the median, and write down their
   share: those pictures are older than their time says (up to 29 ms after a hiccup, that is 9 cm at 3 m/s).
4. Ball at rest on the 2 other marks (not only on the four corners, from which the calibration was made): compare `measured_x_m`, `measured_y_m` with the tape. This needs no clock.
5. Choose the film frames before looking at the log: every n-th with the ball in view, 200 in all. Click the ball's centre, get metres from the same four marks, and take the time from the
   original film file, not from frame number / 240.
6. Fit ONE time offset per film, on the part where the ball turns back or flies: the offset at which the distance between the two paths is most constant. That constant distance is an error
   of the system and stays in. Never fit it on a ball that only rolls one way.
7. AC-6.4 is the median distance over all clicked frames. A click for which the log has no measured position counts as infinitely far; report that share too. A click
   beside a row that step 3 leaves out is not used. Never interpolate over a gap longer than 25 ms.
8. Marker on the ball: click the centre of the ring and of the ball in the same film frame. This needs neither log nor clock.
9. A spreadsheet with a decimal comma must import the file with English number format, or 1.2345 is read as 12345.

## 6. Changes I propose for the runbook (your file, not edited)
- **Section 0, installation:** `pip uninstall -y opencv-python opencv-python-headless`, then `pip install opencv-python`. As it stands now, a second pass leaves `cv2` broken.
- **Section 0, webcam:** the check needs the number of the USB webcam (often `--webcam 1`), and "every command" is "every command that opens the webcam".
- **Section 0:** 4 plain white A4 sheets instead of 2. A white, grey or light blue wall: in front of yellow, orange, red and wooden walls the ring is not shown (Q-19).
- **Section 0, room light:** "twice as bright" is no longer needed for the marker. In simulation the ring was shown in 100 % of the frames from 0.25 to 3 times the room
  light, at most 1.4 cm off. Not full daylight still holds, for the picture itself.
- **Section 2,** a new step after the calibration: `scale-check` as in section 4 above; copy its last line into `reports/HW_<date>.md`. It replaces step 4.3.
- **Section 4.1:** the text about the ring, the swing test and the palm from section 4 above.
- **Section 4.2:** the steps of section 5 above.

## 7. Known limits
**Marker**
- A marker can stay for a moment after the ball is gone, where an open palm is behind it: 64 frames in 300 clips drawn for this (`LOOP`, AC-5.15, has 0 on all sets).
- Nothing warns of a wrong delay (Q-20). 20 ms too short with a partly covered ball: markers in 73 % of the frames, up to 19 cm off.
- Bounces cannot be predicted 60 ms ahead: up to 37 cm off for a moment, the same as without any light.
- A ball thrown out of a hand of saturated skin colour gets its first marker after 100 to 167 ms (17 to 100 ms with the disc of round 2; qc of #36).
- A ball held 0.2 to 0.4 m in front of the wall: the light lands beside it. From 4 cm beside it on, markers in 91 to 93 % of the frames, 8 to 11 % of them more than 2 cm off.

**Scale check:** a lens that bends straight lines by 3 % (a wide webcam may): 30 % of the rooms that are really 2.94 m wide instead of 3.00 are called OK, and 34 % of the right ones get CHECK THE MARKS. Also a camera that darkens its picture after the white was clipped (7 of 20 wrong rooms OK with strong overexposure), a clear plastic sleeve, and paper
that is hardly brighter than the wall with one mark 5 cm off (about 1 room in 20 to 40 OK) get past it.

**Position log (#37):** the camera's own delay is not in it (the time offset of the film takes it in). A row can be late when the whole computer stood still. A webcam driver that needs 2 ms or more to hand out a
picture makes the rule of section 5 refuse logs that were good, and from 6 ms on all of them. Not tried on Windows or on a network drive.

**Depth (#17, #34):** not used by the app yet. A ball radius that is 3 % off shows a ball on the wall 7 cm in front of it. What "planar" promises: Q-21.

**Latency:** the latency test runs no tracker, so AC-6.2 leaves out the tracking time. A webcam slower than 60 fps makes the median too long (up to 8 ms at 30 fps). A DLP projector
with a colour wheel can read 2 to 3 ms too short: treat a p95 of 56 to 60 ms as undecided. Film in SDR.

**Tracking** ("as before": it was so before this round)
- A ball that is half hidden, or touches an orange poster, when it is first seen is shown in more of the frames (#38, needs a real calibration): half behind an arm 89 → 97 %, touching an orange poster 79 → 91 %. Not where an arm in warm light has the ball's
  colour itself, and not with another ball than the kit's (radius 3.3 cm).
- An orange bar with a round end of about the ball's width, half covered by an arm when it comes into view, is taken for the ball: in 32 of 72 clips already before this round, now in 8 more, 5 of them for the whole clip.
  A larger orange disc beside the ball is taken for it too (as before). Keep both out of the room.
- After a half hidden start the marker can jump up to 12.6 cm beside the ball for a few frames (1 of 24 clips), and after a complete cover the track can go on with the hand: 176 more
  wrong frames in 6 of 32 clips, on top of 847 before this round.
- When the first thing in view is only a sliver of the ball (coming out from behind an arm or lying in front of an orange poster), its size is learnt too small and the whole ball is refused after that: in
  one clip a ball in plain view was not shown for 17 frames. In front of a poster the scrap itself can be shown in the wrong place (S2 seed 951081: 5.1 % of the
  frames, AC-1.13 allows 1 %). Also with a real calibration, and as before. It is rare (1 of 200 pendulum clips) and the first thing to repair next.
- Skin: a hand in warm light, or dark skin in a tone that qc made up, can be taken for the ball while it is in view (as before). A hand that closes over the ball is followed
  longer since #39 in single clips (the worst of 224: 5 → 46 frames). Look at it with real hands in the first session.
- Without a ball in the picture, orange things can be shown as one: a poster that swings (342 frames in 48 clips), or 4 hands and 3 orange posters at once (50 of 192 clips), as before.
- A wall whose colour is close to the ball's (light wood): about 1.3 s per frame (as before). A very large orange poster (480 × 280 px): 25 to 38 ms per frame (as before, reviews of #39).
  While a half hidden ball is followed beside a poster: 23 ms instead of 11 (#38). 60 fps leave 16.7 ms.
- Large red posters: the ball is seen in 0 to 27 % of the frames (as before).

## 8. Rules: what you should know
- `livewall/feasibility.py` holds reference solutions (D-009) and builders must not read it. In round 3 some commands touched it. One showed lines of it: a search of the builder of #34 was too
  wide and printed three imports, one registry import and one line that appends clip metrics; the reviewer of #34 judged the change to be the builder's own work. The PR text of #34 does not mention this search. The others showed nothing: three
  builders (#35, #37, #38) counted lines with `wc -l livewall/*.py`, two searches (builder of #38, qc of #37) ran over it, and copies of the whole package folder for tests contained it. All reported it themselves.
- The commit message of #35 on main names the options of `scale-check` wrongly (my mistake). Right: `--calib room.json`, `--image wall.png`.

## 9. Open questions for you
Details and numbers are in `docs/QUESTIONS.md`.

| | Question | My proposal |
|---|---|---|
| 1 | The ring is not shown in front of a yellow, orange, red or wooden wall or an open palm (Q-19). Is that acceptable as a condition of the room? | Yes: a white, grey or light blue wall, the ball in the fingers. |
| 2 | Nothing warns of a wrong delay any more (Q-20). Enough for the demo? | Yes. Later the delay can be estimated from the ring itself. |
| 3 | "Planar" now speaks about the last 4 seconds of seen ball, SPEC 5.6 and ACCEPTANCE 2c say "end of clip" (Q-21). | Correct the two sentences. |
| 4 | AC-6.6: all edges together, or the worse of the two directions? 2 sheets or 4 (Q-22)? | The worse direction, and 4 sheets. |
| 5 | AC-6.4: the measured position or the marker? Should the comparison with the film become a command (Q-23)? | The measured position; yes, after the first film. |
| 6 | Should the bench give the tracker the ball's radius, as the app does (Q-24)? | Yes, as a decision of its own: the gates get easier in the rare hard clips. |
| 7 | AC-1.8 passes on 17 of 20 unseen sets, on the second list on 8 of 10 (Q-25). Does it hold for you? | **Answered 2026-12-23: accepted for now.** In all 4 of 120 sets fail, three of them by one frame, and nothing false is shown in the three. Ten new sets after the next tracking round. |
| 8 | 37 branches that are done are still on GitHub; deleting them does not work from here. | Delete the ones listed below. Two were never merged, their numbers are in PROGRESS.md: `wsA/first-view-size` (#19) and `wsE/marker-own-light` (not needed since the ring). |

Branches to delete: `docs/licence`, `qc/referee-round2`, `qc/round3`, `wsA/calibrated-radius`, `wsA/first-view-size`, `wsA/offscreen-crash`, `wsA/pin-part-limits`, `wsA/projector-residual`, `wsA/robust-init`, `wsA/steady-speed`, `wsA/still-ball`, `wsB/bounded-depth`, `wsB/depth-from-size`, `wsB/heel-walk`, `wsB/live-velocity`, `wsB/mage-scale`, `wsB/planar-flag`, `wsC/barcode-locator`, `wsC/docs-latency`, `wsC/onset-extrapolation`, `wsC/phone-video`, `wsC/staircase-reversals`, `wsC/strip-orientation`, `wsC/study-runner`, `wsC/video-warnings`, `wsD/stroke-templates`, `wsE/calibrate-corner-order`, `wsE/demo-app`, `wsE/g2g-responder`, `wsE/hardware-commands`, `wsE/marker-own-light`, `wsE/normalised-calibration`, `wsE/position-log`, `wsE/predictor`, `wsE/projector-renderer`, `wsE/ring-marker`, `wsE/scale-check`.
