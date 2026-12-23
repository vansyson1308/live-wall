# HANDOFF: round 3 (2026-12-22/23)

Read this first, then `docs/PROGRESS.md` (what was tried, what is left). Rounds 1 and 2 are in the git history of this file.

## 1. Where things stand
@@STATUS@@
- Round 3 did your backlog of D-022: the marker is a ring that leaves the ball unlit (#36), bounded memory for the depth (#34), `scale-check` for the metres of
  the wall (#35), the position log (#37), the ball's radius for the tracker (#38). One more came out of the unseen seeds: the ball stays measured where a hand or a poster touches it (#39, AC-2.6).
- **Everything is simulated.** No real webcam, phone film or projector was available.
- `MILESTONE` (M4), `reports/RATCHET.json` and the protected files are untouched; raising them is yours.

## 2. Gate table
@@TABLE@@

The 8 gates of M6 (AC-6.1 to 6.8) need the hardware. There are commands now for AC-6.1, 6.2, 6.3, 6.4 (the log; the comparison with the film is by hand) and 6.6.
AC-6.5, 6.7 and 6.8 have none.

### Unseen seeds (your sign-off rule: seed 0 and at least 9 of 10 unseen sets; AC-1.9 and AC-5.15 on every set)
@@UNSEEN@@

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
- The second and third command are needed because the project installs the headless OpenCV, which cannot open windows. A later `pip install -e .` can bring it
  back; then repeat the two lines.
- Keys: **q** or **Esc** quit, **m** changes the mode, **h** latency display, **f** full screen.
- Without `--calib` the scale is a guess (the picture is taken as a wall 4 m wide, `--wall-width-m`) and the picture says UNCALIBRATED.
- Check speed and picture size without a window: `python -m livewall app --webcam 0 --headless --max-frames 300`.
- The app writes no pictures and no video to disk.

## 4. With a projector
Follow `docs/HARDWARE_RUNBOOK.md`. In short:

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
4. **The marker on the ball**, with the median of step 3 in place of 60, and a file for the positions.
```bash
python -m livewall app --projector room.json --display 1 --motion-to-photon-ms 60 --log-positions roll.csv
```

- The marker is a green ring round the ball; the ball inside it stays dark. Nothing has to be learnt, the ring does not blink, key l is gone.
- **Swing the ball evenly first.** If the ring trails behind it the delay is set too short, if it runs ahead too long. The app does not warn of a wrong delay.
- "Too much of the ball's colour here": something orange, yellow, red or wooden is behind the ball, or an open palm. Hold the ball in the fingers.
- `--display 1` is the second screen. If the picture lands on the wrong one: `--display-pos=X,Y` (with the `=`). On a Mac always, because the program cannot find
  the screens there.
- Another webcam than the first one: `--webcam 1` in steps 1 and 3; the others take it from `room.json`.
- The projector's own settings (game mode, input, keystone) are part of the delay: film in the mode in which the marker will run. After a change of keystone or
  picture size calibrate again.

What to look at first, because it could not be tried here:
1. Whether the picture lands on the right display and fills it.
2. Whether the camera delivers 60 fps at 1280x720 and the laptop keeps up (`--headless` line of section 3; below 55 fps add `--width 960 --height 540` to every command).
3. The real delay from motion to light, before you judge the marker.

## 5. Comparing the position log with a film (AC-6.4)
The log has one row per camera picture: time, measured position, status, the marker's position and the time it is for. A film has another clock, so one time offset per
film has to be found, and how it is found decides whether the result is honest: fitted on the smallest distance, a log that is 3 cm off reads 0.4 cm on a one-way roll.

1. Phone right next to the webcam (within 10 cm), on a tripod, 240 fps, the four corner marks in view. 50 cm to the side adds about 1.7 cm for a ball 10 cm in front of the wall.
2. One start of the app, one log and one film (under 1 minute) per kind of motion. In every film the ball must also **turn back or fly**: there and back, a pendulum or a throw.
3. Once per session make the computer very busy for a second while the app runs. Then look at the column `waited_for_picture_ms`: its smallest value must be below a quarter of its median. If it
   is not, the log cannot be used: calibrate with a smaller picture and repeat. If it is, leave out every row in which the column is empty or below half of the median, and write down their
   share: those pictures are older than their time says (up to 29 ms after a hiccup, that is 9 cm at 3 m/s).
4. Ball at rest on the marks: compare `measured_x_m`, `measured_y_m` with the tape. This needs no clock.
5. Choose the film frames before looking at the log: every n-th with the ball in view, 200 in all. Click the ball's centre, get metres from the same four marks, and take the time from the
   original film file, not from frame number / 240.
6. Fit ONE time offset per film, on the part where the ball turns back or flies: the offset at which the distance between the two paths is most constant. That constant distance is an error
   of the system and stays in. Never fit it on a ball that only rolls one way.
7. AC-6.4 is the median distance over all clicked frames. A click for which the log has no measured position counts as infinitely far; report that share too. A click
   beside a row that step 3 leaves out is not used. Never interpolate over a gap longer than 25 ms.
8. Marker on the ball: click the centre of the ring and of the ball in the same film frame. This needs neither log nor clock.
9. A spreadsheet with a decimal comma must import the file with English number format, or 1.2345 is read as 12345.

## 6. Changes I propose for the runbook (your file, not edited)
- **Section 0:** 4 plain white A4 sheets instead of 2. A white, grey or light blue wall: in front of yellow, orange, red and wooden walls the ring is not shown (Q-19).
- **Section 0, room light:** "twice as bright" is no longer needed for the marker. In simulation the ring was shown in 100 % of the frames from 0.25 to 3 times the room
  light, at most 1.4 cm off. Not full daylight still holds, for the picture itself.
- **Section 2,** a new step after the calibration: `scale-check` as in section 4 above; copy its last line into `reports/HW_<date>.md`. It replaces step 4.3.
- **Section 4.1:** the text about the ring, the swing test and the palm from section 4 above.
- **Section 4.2:** the steps of section 5 above.

## 7. Known limits
**Marker**
- Nothing warns of a wrong delay (Q-20). 20 ms too short with a partly covered ball: markers in 73 % of the frames, up to 19 cm off.
- Bounces cannot be predicted 60 ms ahead: up to 37 cm off for a moment, the same as without any light.
- A ball thrown out of a hand of saturated skin colour gets its first marker after 100 to 167 ms.
- A ball held 0.2 to 0.4 m in front of the wall: once the ring is 4 cm off, markers in 91 to 93 % of the frames, 8 to 11 % of them more than 2 cm off.

**Scale check:** a camera that darkens its picture after the white was clipped (7 of 20 wrong rooms OK with strong overexposure), a clear plastic sleeve, and paper
that is hardly brighter than the wall with one mark 5 cm off (about 1 room in 20 to 40 OK) get past it.

**Position log (#37):** the camera's own delay is not in it (the time offset of the film takes it in). A row can be late when the whole computer stood still. A webcam driver that needs 2 ms or more to hand out a
picture makes the rule of section 5 refuse sessions that were good, and from 6 ms on all of them. Not tried on Windows or on a network drive.

**Depth (#17, #34):** not used by the app yet. A ball radius that is 3 % off shows a ball on the wall 7 cm in front of it. What "planar" promises: Q-21.

**Latency:** the latency test runs no tracker, so AC-6.2 leaves out the tracking time. A webcam slower than 60 fps makes the median too long (up to 8 ms at 30 fps). A DLP projector
with a colour wheel can read 2 to 3 ms too short: treat a p95 of 56 to 60 ms as undecided. Film in SDR.

**Tracking** ("as before": it was so before this round)
- A ball that is half hidden, or touches an orange poster, when it is first seen is now found at once in most clips (#38, needs a real calibration). Not where an arm in warm light has the ball's
  colour itself, and not with another ball than the kit's (radius 3.3 cm).
- An orange bar with a round end of about the ball's width, half covered by an arm when it comes into view, is taken for the ball: 8 of 72 clips, 5 of them for the whole clip.
  A larger orange disc beside the ball is taken for it too (as before). Keep both out of the room.
- After a half hidden start the marker can jump up to 12.6 cm beside the ball for a few frames (1 of 24 clips), and after a complete cover the track can go on with the hand (6 of 32 clips; after a whole
  first view as before).
- A ball that lies in front of an orange poster from the start can be found late, also with a real calibration.
- Skin: a hand in warm light, or dark skin in a tone that qc made up, can be taken for the ball while it is in view (as before). Look at it with real hands in the first session.
- Without a ball in the picture, orange things can be shown as one: a poster that swings (342 frames in 48 clips), or 4 hands and 3 orange posters at once (50 of 192 clips), as before.
- A wall whose colour is close to the ball's (light wood): about 1.3 s per frame (as before). A very large orange poster (480 × 280 px): 25 ms per frame (as before).

## 8. Rules: what you should know
- `livewall/feasibility.py` holds reference solutions (D-009) and builders must not read it. In round 3 some commands touched it. One showed lines of it: a search of the builder of #34 was too
  wide and printed three imports, one registry import and one line that appends clip metrics; the reviewer of #34 judged the change to be the builder's own work. The others showed nothing: three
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
| 7 | 37 branches that are done are still on GitHub; deleting them does not work from here. | Delete the ones listed below. Two were never merged, their numbers are in PROGRESS.md: `wsA/first-view-size` (#19) and `wsE/marker-own-light` (not needed since the ring). |

Branches to delete: `docs/licence`, `qc/referee-round2`, `qc/round3`, `wsA/calibrated-radius`, `wsA/first-view-size`, `wsA/offscreen-crash`, `wsA/pin-part-limits`, `wsA/projector-residual`, `wsA/robust-init`, `wsA/steady-speed`, `wsA/still-ball`, `wsB/bounded-depth`, `wsB/depth-from-size`, `wsB/heel-walk`, `wsB/live-velocity`, `wsB/mage-scale`, `wsB/planar-flag`, `wsC/barcode-locator`, `wsC/docs-latency`, `wsC/onset-extrapolation`, `wsC/phone-video`, `wsC/staircase-reversals`, `wsC/strip-orientation`, `wsC/study-runner`, `wsC/video-warnings`, `wsD/stroke-templates`, `wsE/calibrate-corner-order`, `wsE/demo-app`, `wsE/g2g-responder`, `wsE/hardware-commands`, `wsE/marker-own-light`, `wsE/normalised-calibration`, `wsE/position-log`, `wsE/predictor`, `wsE/projector-renderer`, `wsE/ring-marker`, `wsE/scale-check`.
