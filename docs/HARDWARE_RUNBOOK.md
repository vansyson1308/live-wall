# HARDWARE RUNBOOK — first projector session (M6)

Do this only when `reports/BENCH.md` on main shows every M1–M5 software gate PASS (D-021). Each step
says which gate it measures; write the numbers into `reports/HW_<date>.md` and commit.

## 0. What to bring
- Laptop (the reference laptop: set `LIVEWALL_MACHINE_ID=reference-laptop`), charger.
- Projector (HDMI, ≥ 2000 lm for a lit classroom) and HDMI cable; set it to "Extend", not "Duplicate".
- USB webcam that does 60 fps at 1280×720 (check: `python -m livewall app --webcam 0 --headless
  --max-frames 300` prints the measured fps). Tripod or tape to fix it near the projector.
- Phone with 240 fps slow motion; small tripod.
- An LED on a push button (any 5 mm LED + coin cell + button), the kit ball (orange, 6.6 cm), a tape
  measure, 4 pieces of masking tape, 2 A4 sheets.
- Room: a matte, light wall area of about 4 × 2.25 m; dim the lights for the first run.

## 1. Set up (15 min)
1. Projector 2.5–3.5 m from the wall, image about 4 m wide; keystone off.
2. Webcam beside the projector, seeing the whole projected area with a margin; lock exposure and
   white balance if the camera app allows it.
3. Tape 4 marks at known positions inside the projected area (corners of a 3 × 1.5 m rectangle);
   measure them. Stick the 2 A4 sheets on the wall (accidental rulers for the auto-scale check).

## 2. Calibrate (AC-6.1, AC-6.6)
1. `python -m livewall calibrate --webcam 0 --display 1 --out room.json`. It projects patterns and
   saves the result; it refuses a bad fit and says why (reflections, camera moved, too dark).
2. Gate AC-6.1: the reported reprojection error ≤ 3 px.
3. Point at each tape mark with the ball held still; the app shows its wall position: the difference
   from your tape measurement is the static registration error (target ≤ 1 cm in simulation).
4. AC-6.6: compare the auto-scale from the A4 sheets with the tape (≤ 2%).

## 3. Glass-to-glass latency (AC-6.2, AC-6.3)
1. `python -m livewall app --g2g --led-roi x,y,w,h --display 1` (draw the ROI round the LED as the
   app asks). The wall response patch lights when the camera sees the LED.
2. Film LED and wall patch together with the phone at 240 fps, press the button ~40 times, 0.5 s apart.
3. `python -m livewall g2g --video phone.mp4 --led-roi … --wall-roi …` (ROIs in the phone video).
4. Gates: p95 ≤ 60 ms (AC-6.2), SD ≤ 8 ms (AC-6.3). If the projector has a "game mode", measure
   with and without it and report both.

## 4. Tracking and walk on the real wall (AC-6.4, AC-6.5)
1. `python -m livewall app --projector room.json --display 1`; throw the ball across the wall
   20 times; roll it along a ruler taped to the wall for a static check.
2. AC-6.4 real median error ≤ 2 cm: measured against WildTrack3D offline labels once AC-6.7 holds,
   or against manual clicks on 200 frames of a 240 fps phone video.
3. Walk mode needs the pose model (not wired in the app yet): skip AC-6.5 until it is.

## 5. Privacy and safety
- No face images or video are stored by the app; phone videos for latency show only the LED and wall.
  Delete them after the analysis.
- Never point the projector into children's eyes; keep the throw area clear.
- Children are not part of M6. Study A/B need parental consent and the school's approval first
  (docs/STUDY_PROTOCOL.md; Law 91/2025/QH15, Decree 356/2025/NĐ-CP).
