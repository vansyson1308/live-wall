# HARDWARE RUNBOOK

Sections 1–4 are one visit: calibration, metres, latency, marker (AC-6.1 to 6.4, 6.6). If time runs out
after section 3, that is already a complete result. Write the numbers into `reports/HW_<date>.md`.
In every command below `--webcam 1` stands for the number of the USB webcam found in section 0.

## 0. At home, the day before (no projector needed)
1. Windows laptop, Python 3.11, this repository, then in its folder, exactly these lines:
   ```
   pip install -e .
   pip uninstall -y opencv-python opencv-python-headless
   pip install opencv-python
   setx LIVEWALL_MACHINE_ID reference-laptop
   ```
   Open a new terminal after `setx`. After every later `pip install -e .` repeat lines 2 and 3.
2. Find the webcam: `python -m livewall app --webcam 1` (then 0, 2). A window must show its picture and
   follow the orange ball. If it takes very long to open or gives an error, type
   `set OPENCV_VIDEOIO_PRIORITY_MSMF=0` first (PowerShell: `$env:OPENCV_VIDEOIO_PRIORITY_MSMF=0`); it
   selects another Windows camera driver for this terminal. Not tried on a real camera yet.
3. Its speed: `python -m livewall app --webcam 1 --headless --max-frames 300`. It must say about
   60 fps. Below 55: more light, or add `--width 960 --height 540` to every command that opens the
   webcam (not to `g2g --video`).
4. The laptop's speed: `python -m livewall bench`, plugged in, nothing else open. AC-3.1, 3.2 and 5.7
   are judged here for the first time.
5. A second monitor or a TV on HDMI, set to "Extend": `python -m livewall app --g2g --webcam 1
   --display 1`. This shows whether the picture lands on the second screen and fills it. Draw a
   region round any lamp you can switch.
6. Film 5 seconds with the phone at 240 fps, HDR off, copy the original file by cable and look at its
   properties: it must still have 240 (or 239.x) fps.

**Bring:** laptop and charger, HDMI cable, USB webcam with 60 fps on a tripod, phone with 240 fps on a
second tripod, an LED with its button on wires, the kit ball (orange, 6.6 cm), masking tape, tape measure,
**4 plain white A4 sheets**.
**Room:** a matte **white, grey or light blue** wall of about 4 × 2.25 m. The ring is not shown in front of
yellow, orange, red or wooden walls. One ball, nothing else orange or red in view. Normal room light, no
full daylight on the wall.

## 1. Set up (15 min)
1. Projector 2.5–3.5 m from the wall, picture about 4 m wide, keystone off, "game mode" on, "Extend".
2. Webcam next to the projector, whole picture in view with a margin. Nobody touches it afterwards.
3. Tape 4 marks at the corners of a 3 × 1.5 m rectangle inside the picture, and 2 more marks elsewhere
   inside it. Measure the four sides **and both diagonals** (3.354 m each): equal diagonals mean a true
   rectangle.
4. Tape the 4 A4 sheets flat on the wall, one near each mark, two lying and two upright, tape only at the
   corners.

## 2. Calibrate (AC-6.1, AC-6.6)
1. `python -m livewall calibrate --out room.json --webcam 1 --display 1`; click the four marks: bottom
   left, bottom right, top right, top left. AC-6.1: reprojection error ≤ 3 px.
2. `python -m livewall scale-check --calib room.json --display 1`; click the corners of the sheets.
   AC-6.6: OK in **both** directions. "Overexposed": cover the projector's lens, light the room.
   NOT OK or CHECK THE MARKS: measure the marks again before anything else.
3. Take the sheets down.

## 3. Latency (AC-6.2, AC-6.3) — filming guide: docs/LATENCY_MEASUREMENT.md
1. `python -m livewall app --g2g --webcam 1 --display 1 --log presses1.json`.
2. Film LED and wall patch together at 240 fps in SDR. First press within 3 s, at least 50 presses at
   uneven intervals, 0.3 s dark in between; count them. Copy the original file by cable.
3. `python -m livewall g2g --video film1.mp4 --presses 50 --log presses1.json`.
4. AC-6.2: p95 ≤ 60 ms; AC-6.3: SD ≤ 8 ms. **Expect 70–90 ms from ordinary equipment**: a webcam (25 ms),
   a projector (20–30 ms), waiting for the next camera picture and the next refresh (8 ms each, on
   average) add up to that in our rehearsal. A miss is a finding about the equipment, not a failure of
   the session. Go on, and send the numbers.
5. Repeat with game mode off (`presses2.json`, `film2.mp4`). Keep the median of the better mode.

## 4. Marker on the ball (AC-6.4)
1. `python -m livewall app --projector room.json --display 1 --motion-to-photon-ms <median>
   --log-positions rest.csv`. A green ring round the ball; the ball stays unlit.
2. Swing the ball evenly. The ring trails: the delay is set too short. It runs ahead: too long.
3. Hold the ball in the fingers, not in front of the open palm, close to the wall.
4. Ball at rest on the 2 extra marks: write down the position shown and the tape's.
5. One start, one new log name and one film (240 fps, under 1 minute, phone within 10 cm of the webcam, all
   four marks in view) for each of: pendulum, rolling there and back, 10 throws. In every log make
   the computer busy for a second once (open a large program). Evaluation: docs/HANDOFF.md section 5.
6. Walk mode (AC-6.5) needs the pose model: later.

## What to send for QC
`room.json`, the text the commands printed, `presses*.json`, `film*.mp4` (originals), the `.csv` logs, one
photo of the set-up, make and model of webcam, projector and phone.

## 5. Privacy and safety
- No face images or video are stored by the app; phone videos for latency show only the LED and wall.
  Delete them after the analysis.
- Never point the projector into children's eyes; keep the throw area clear.
- Children are not part of M6. Study A/B need parental consent and the school's approval first
  (docs/STUDY_PROTOCOL.md; Law 91/2025/QH15, Decree 356/2025/NĐ-CP).
