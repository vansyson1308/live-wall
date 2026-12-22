# HARDWARE RUNBOOK

**Session 1** (sections 0–3) measures calibration and latency: AC-6.1, 6.2, 6.3. It does not use the
marker and can be done now. **Session 2** (section 4) needs round 3 (`LOOP` gates PASS). Write the
numbers into `reports/HW_<date>.md` and commit.

## 0. Bring and prepare
- The reference laptop (`LIVEWALL_MACHINE_ID=reference-laptop`), charger. Python 3.11, this repository, then:
  `pip install -e .`, `pip uninstall -y opencv-python-headless`, `pip install opencv-python` (the
  headless OpenCV cannot open windows). Try `python -m livewall app --webcam 0` at home first.
- Projector and HDMI cable, display set to "Extend"; a USB webcam with 60 fps at 1280×720, on a tripod.
  Check: `python -m livewall app --webcam 0 --headless --max-frames 300`. Below 55 fps add
  `--width 960 --height 540` to every command.
- A phone with 240 fps slow motion, HDR off, on a second tripod.
- An LED with a button **on wires**, so the finger stays away from the LED. Masking tape, tape measure,
  2 A4 sheets, the kit ball (orange, 6.6 cm).
- A matte light wall of about 4 × 2.25 m. **One ball, nothing else orange or red in view.**
- Room light: with a white picture the wall should look about twice as bright as with the projector
  covered. Neither a dark room nor full daylight.

## 1. Set up (15 min)
1. Projector 2.5–3.5 m from the wall, picture about 4 m wide, keystone off, "game mode" on.
2. Webcam next to the projector, whole picture in view with a margin. Nobody touches it afterwards.
3. Tape 4 marks at the corners of a 3 × 1.5 m rectangle inside the picture, and 2 more marks
   elsewhere inside it (one near the middle). Measure all of them from the bottom left mark.

## 2. Calibrate (AC-6.1)
1. `python -m livewall calibrate --out room.json --display 1`; click the four corner marks: bottom left,
   bottom right, top right, top left. A bad fit is refused with the reason.
2. AC-6.1: reprojection error ≤ 3 px. Compare the picture size it prints with the tape.
3. Hold the ball on each of the 2 OTHER marks with `python -m livewall app --projector room.json
   --display 1` and write down the position shown next to the measured one.

## 3. Latency (AC-6.2, AC-6.3) — filming guide: docs/LATENCY_MEASUREMENT.md
1. `python -m livewall app --g2g --display 1 --log presses.json`.
2. Film LED and wall patch together at 240 fps in SDR. At least 50 presses, at uneven intervals, wall
   dark for 0.3 s in between; count them. Copy the original file (not through a chat app).
3. `python -m livewall g2g --video film.mp4 --presses 50 --log presses.json`.
4. AC-6.2: p95 ≤ 60 ms (56–60 is undecided); AC-6.3: SD ≤ 8 ms. Repeat once with game mode off.
5. Keep the median: it is `--motion-to-photon-ms` in session 2.

## 4. Marker on the ball (session 2, after round 3)
1. `python -m livewall app --projector room.json --display 1 --motion-to-photon-ms <median>`.
2. Ball at rest at 5 marks, 10 slow rolls, 20 throws, a pendulum. AC-6.4 (median ≤ 2 cm): the position
   log against manual clicks on 200 frames of a 240 fps film.
3. AC-6.6: auto-scale from the A4 sheets against the tape (≤ 2%), when the command exists.
4. Walk mode (AC-6.5) needs the pose model: later.

## 5. Privacy and safety
- No face images or video are stored by the app; phone videos for latency show only the LED and wall.
  Delete them after the analysis.
- Never point the projector into children's eyes; keep the throw area clear.
- Children are not part of M6. Study A/B need parental consent and the school's approval first
  (docs/STUDY_PROTOCOL.md; Law 91/2025/QH15, Decree 356/2025/NĐ-CP).
