# Measuring end-to-end latency (hardware phase, M6)

Software timestamps miss camera exposure/readout/USB and projector processing/scan-out, so the
number that matters is measured optically. **To do the measurement, go to *Filming steps*.** The sections before it are about the
analysis code.

## Setup
1. A phone filming at ≥ 240 fps sees, in one shot: an **event LED** (or the ball crossing a taped
   line) and the **response patch** that LiveWall flips when *it* detects that event, plus the
   **frame-counter barcode** LiveWall draws (Gray-coded, `latency/glass2glass.py`).
2. Trigger ≥ 50 events, spaced ≥ 0.5 s, during each condition (idle, ball tracking, walk mode).
3. Analyse with `paired_latencies()` / `pair_events()` (event onset → next response onset, see
   *Onset analysis* below). The barcode tells which camera frame produced each response, splitting
   the total into capture→processing→display.

## Onset analysis (`latency/glass2glass.py`)
- **Onset = start of the rise**, not a threshold crossing: a fixed threshold crosses a slow or dim
  rise later than a fast, bright one and biases the latency. Each edge is normalised by its own
  baseline and plateau and fitted with a linear rise averaged over the camera exposure
  (`exposed_ramp`); the onset is the posterior mean of the rise start. The rise time is pooled over
  all edges of one signal (empirical Bayes), so the fast LED and the slow projector are both
  handled without telling the analyser which is which.
- **Detection thresholds are relative**: `thresholds=(0.5, 0.3)` are fractions of each signal's own
  low→high range (hysteresis: re-armed below 0.3).
- **Exposure**: `exposure_s` defaults to one frame interval. Pass the real shutter time when the
  camera app reports it: with a short shutter and a rise shorter than a frame, the default puts the
  start up to half the rise late.
- **Refusals** (onset NaN, per-event reason from `pair_events`): `no_baseline` / `no_plateau` (rise
  at the start or end of the recording, one-frame flash), `low_snr` (edge height < 10 noise SD),
  `rise_too_slow` (the 10–90 % part spans > 32 frames: fades, not rises), `non_finite` (a dropped
  frame or broken timestamp inside the fitted samples; elsewhere such samples are just skipped). An
  event whose response cannot be timed gets no latency; it is never paired with a later response.

### Limits
- Only rising (dark → bright) edges are timed. A bright → dark response is timed at its *end* (the
  next rising edge): make the response patch switch dark → bright, or invert the signal first.
- The signal must be proportional to light. A gamma-encoded video (e.g. 2.2) makes a linear rise
  concave and puts the start up to ~2 ms early (simulation, 8 ms rise at 240 fps): linearise first.
- A fast edge (rise shorter than the exposure) is located from many edges with different sub-frame
  phases; with few edges (~12) at low SNR it can come out up to half an exposure early. Record
  ≥ 50 events per condition as above.
- Simulated accuracy (AC-3.3 recording, 26 seeds): per-event P95 0.63–1.12 ms; exponential (3 ms)
  response instead of linear: P95 < 3 ms.

## Filming steps (LED, webcam, projector, phone)
Two commands: `app --g2g` lights the wall while you film, `g2g --video` reads the film. Gates and equipment:
`docs/HARDWARE_RUNBOOK.md`. All options: `python -m livewall app --help`, `python -m livewall g2g --help`. If something is
refused, see *Messages and what to do*.

**Nobody has done this with a real projector, webcam and phone yet.** Our own judgement, not tried: lock the focus, copy by
cable, close other programs, check the projector's rear / ceiling setting, keep reflections off the strip.

**Set up**
1. Fix the LED beside the projected picture, at the height of the white answer patch, but not in the patch or in the
   frame-counter strip. The patch appears on the side of the wall away from the LED. The LED must be at least 4 px wide in the
   webcam picture.
   **Put the button on wires, away from the LED.** A finger in the LED region one webcam frame before the LED makes the latency
   16.7 ms too short (60 fps; 33 ms at 30 fps), and **the app says `ok`**. It notices a finger that comes two frames early or more
   only if the LED is clearly brighter than the finger in the webcam picture. A brightly lit finger beside a red LED can get `ok`
   however early it comes. If every press does it, the small spread hides it.
2. Switch off lamps that flicker, but keep **good light for the webcam**: in low light some webcams slow down or skip
   pictures, and answers can then come over 100 ms late. Do not move the webcam, the LED or a lamp after this.
3. Set up the projector as you will use it later: "Extend", not "Duplicate"; picture mode (game mode), keystone, picture
   processing, input, refresh rate. **The delay belongs to these settings too**: write them down, and measure again after any
   change. After a change of keystone or picture size, `calibrate` again first. With and without game mode are two films and two
   medians. Then, LED **off** and no hand near it:
   ```
   python -m livewall app --g2g --webcam 0 --display 1 --log presses.json
   ```
   - Use the webcam and the picture size that `calibrate` used (`--webcam 0`, `1`, …; `--width`, `--height` if you gave them): the
     delay belongs to them.
   - No command writes over a file. For a second film give another name, for example `--log presses2.json`. Or let the program
     number them: `calibrate --run new` makes a folder `runs/<date>-…/` for the visit, and `--run last` in place of `--log`,
     `--out` and the name of the calibration finds it again (`calibrate`, `app`, `g2g`, `scale-check`).
   - It prints the screens it found. If the picture is on the wrong one: `--display N`, or `--display-pos X,Y`.
   - It asks you to draw a rectangle round the LED in the window "LiveWall camera", at least 6 x 6 px and at most 120 px wide. The
     picture stands still; it was taken just after the start. To see the LED lit in it, hold the button while you start the
     command. **Let go before you press Enter.** It prints `next time: x,y,w,h`; with `--led-roi x,y,w,h` you need not draw
     again as long as nothing has moved.
4. Wait for `ready for a press` in that window. Press once: the patch must light up and go dark again with the LED. After a press
   it says `wait` for a moment. If it says `not ready: …`, do what the text says. "Press r" means: LED off, hand away, then the
   key `r`; the app learns the dark LED again.

**Film**

5. Phone on its tripod, sideways (landscape), not upside down, back camera, no mirror effect. LED, patch and strip in
   one shot, LED and patch at the same height in the picture. The LED must not shine on the patch. The phone must not move
   while it films.
6. Slow motion at **240 fps, in SDR**: switch HDR (HLG, Dolby Vision, HDR10) off in the camera app. Take a mode that really
   films 240 pictures per second, not one that calculates pictures in between. Lock exposure and focus. LED and patch must not
   be burnt out to plain white.
7. LED off. Press the key `n` in the window "LiveWall camera"; it must show `0 presses`. Then start filming, and make the first
   press **within 3 s**; step 10 needs it. Press the button **at least 50 times** by hand (the runbook says about 40: 50 holds) and
   **count the presses**: short presses, at least 0.5 s apart, at **uneven** intervals, and never less than 0.3 s dark between
   two presses. Film 1 s more after the last one. With 10 presses or fewer the tool can check neither the film's clock nor
   whether the film holds every picture twice.
8. The app prints one line for each press. `NOT COUNTED` means that something, mostly a finger, lit the wall before the LED did;
   step 10 leaves these presses out. `ok` only means that the app noticed nothing (step 1). A press with any other message stays
   in the result, late answers too. If more than one press in ten is not counted, or a message comes again and again, fix the
   cause and film again: where some fingers are noticed, others are not.

   Stop the film, then press `q` at once, **not `n`**: the app writes `presses.json`. After `n` the presses of the film are
   still in it, as `before_n`, but `g2g` does not use them. If the program or the computer stops in the middle,
   `presses.unfinished.json` has every press except perhaps the last; `g2g` reads it too. `camera … at … fps` in its last line is the webcam's real
   rate, but only over the last 600 pictures (10 s at 60 fps); the window shows the same while you press. If it is clearly below
   60 fps, there was too little light or the computer was too slow. `WARNING: this computer is slower than the camera` does not
   come every time. This delay is in your film: close other programs and film again.
9. Copy the phone's **original file** by cable. A messenger or a video editor compresses it again. Not checked: trimming
   on the phone may do so too, and an iPhone may need the setting that keeps originals.

**Analyse**

10. Run
    ```
    python -m livewall g2g --video phone.mp4 --log presses.json --out latency.json
    ```
    - In a visit with `--run`, the same without file names: `python -m livewall g2g --video phone.mp4 --run last`. It takes the
      log whose presses fit the film, and says which one.
    - `--out` writes the result, with every reason and every press, to a new file. If there is a file with this name already, the
      command stops before it reads the film: give another name. Without `--log` or `--out` it works too, but then it says
      `keep the film`.
    - It says `looking for the lit patch (up to half a minute) ...` and puts a picture together from the first seconds of the film
      (1500 pictures, 6 s at 240 fps), so that LED and patch are both lit in it. Then it asks for two rectangles: one close round
      the LED (little dark in it), one **inside** the lit patch.
    - If it stops with `no press was found in the first seconds of the film`: film again with a press in the first 3 s, or give
      both regions yourself, `--led-roi x,y,w,h --wall-roi x,y,w,h`, in pixels of the **phone video**. The `--led-roi` of step 3 is
      in webcam pixels and does not fit here.
    - It asks how many times you pressed the button while filming. Type **your own count**, not the app's number: a press that the
      app did not see is one of the things to find. The same without a question: `--presses 50`.
11. If it answers `REFUSED: capture_rate_unknown`, the file does not say how fast the phone filmed. Run it again with the rate you
    set on the phone: `--capture-fps 240`. Never guess it: a wrong rate gives a wrong latency.
12. Read the output (example below). The last lines say what the film is worth, with all reasons:
    - `COMPLETE`: nothing is open. `MISSED` beside a gate is then a result about the equipment, not a reason to film again.
    - `NOT A GATE RESULT, FILM AGAIN`: only a new film helps, for example after fewer than 50 presses, or if more than one press
      in ten was left out.
    - `NOT A GATE RESULT YET`: something is open. Your count or the log is missing, or does not agree with the film: solve it, or
      film again (table *your count and the log* below).
    - `REFUSED`: there is no result. The lines after it say what else is wrong: put that right too before you film again.
    - A line `MAY BE TOO GOOD`: a latency may be shorter than the true one. Remove the cause and film again, or check it by
      hand. **The command cannot see your check: it says `NOT A GATE RESULT YET` again, and the owner decides.** Without a note the
      numbers do not count for the gates.

    Write into `reports/HW_<date>.md`: the projector settings, median, p95, SD, the number of presses, how many were refused and left
    out and why, and for every `MAY BE TOO GOOD` three lines, for example:
    ```
    line:     the capture rate of 240 fps was typed in and the film cannot prove it
    checked:  phone set to 240 fps (photo of the setting); webcam at 60 fps (seen in the window during the presses)
    decision: counts / does not count, date, name
    ```
    **Keep the film** until somebody has looked at the result and `latency.json` is saved: only the film can show later what was
    wrong. The command never deletes anything. It says `the film may be deleted after …` only for a `COMPLETE` result that is in
    a file, else `keep the film`. Keep `latency.json` and `presses.json` with your notes, and the
    `….manifest.json` beside each: it says what belongs together.
13. The gates: p95 ≤ 60 ms, SD ≤ 8 ms. No `MAY BE TOO GOOD` does not mean exact: the tool cannot see how the projector's own light
    rises. A DLP projector with a colour wheel makes the latencies 2-3 ms too short, other rises up to about 4 ms (simulation,
    PR #23). If p95 passes its gate by less than that, it is not proven. At 120 fps single presses can be up to 8.5 ms too short.

**Use the delay**

14. Give the **median** to the marker, with the projector settings of the film (step 3):
    `python -m livewall app --projector room.json --display 1 --motion-to-photon-ms MEDIAN`.
    - **An error of 10 ms puts the marker 3 cm off a ball at 3 m/s**, 1 cm at 1 m/s. Set too short, the ring trails behind
      the ball. Set too long, it runs ahead. From 2.3 cm on it lies on the ball. The app does not notice this by itself: measure.
    - The value is in milliseconds, as `g2g` prints it. Less than 5 is refused, because it was meant in seconds. Without the option
      the app assumes 60 ms and says so.
    - The app takes the webcam from `room.json`. With another webcam, calibrate and measure again. The warning
      `webcam 0 is not the one of the calibration` is harmless only if the same webcam got a new number and nobody moved it.
    - The median is not exactly this delay: a press waits half a webcam frame on average, and no tracker runs in the test. At 60 fps
      the two nearly cancel on average (within about 6 ms), so do not add the tracker's time that `comes on top` in the output of
      `g2g`.
    - **If the marker trails behind thrown balls, first look for a wrong measurement: a median that is too short looks the same.**
      Look at the presses in the film: is a finger near the LED before it lights up? One webcam frame early is 16.7 ms, and the app
      says `ok`. Are the capture rate and the projector settings right, 60 fps in the window, no slow-computer warning? If one of
      these is in doubt, film again. **Only if all are right**, try up to one refresh (17 ms) more: when webcam and projector run
      exactly in step, the tracker can cost a whole refresh (simulation, PR #30: 14 ms more, error 5.4 → 0.2 cm). If it does not
      help, or the ring then runs ahead of the ball, go back to the median. This value is for the marker only: the gates are judged by the
      film. Write both down.
    - **With a slower webcam in good light the median is too long**, up to about 8 ms at 30 fps and 20 ms at 15 fps (simulation,
      PR #30). Nothing warns you: use a webcam that really gives 60 fps.
    - `WARNING: this computer is slower than the camera`: the real delay is now longer than the measured one, because no tracker ran
      in the test. Close other programs. If that does not help, calibrate and measure again with a smaller picture
      (`--width 960 --height 540` for both). The warning does not come every time: read the rate in the window here too.

### Example of the output
From a film and a webcam clip made by a computer, 50 presses. **The numbers are no measurement.** The app, during the test (each
`…` stands for text left out here):
```
press 1 at 0.00 s (camera frame 133): ok
press 2 at 0.82 s (camera frame 182): ok
…
press 19 at 12.47 s (camera frame 881): ok
press 20 at 13.28 s (camera frame 930): NOT COUNTED: the ROI got much brighter again during the last press. …
press 21 at 13.88 s (camera frame 966): ok
…
saved presses.json
give it to `g2g --video` with --log
2181 frames | software ms p50 0.8 p95 1.1 max …, NOT the latency (g2g --video measures that) | camera 640x360 at 60.0 fps, longest gap 17 ms | 50 presses answered, not to be counted: 20 | no tracker runs in this mode: its time per frame is not in this latency | no video kept
```
`g2g --video` with `--presses 50 --log presses.json --out latency.json`:
```
log: presses.json
clock: 240.0 fps (file), wall on a 60.0 Hz grid, confirmed
press 1 at 0.00 s: 47.7 ms
press 2 at 0.81 s: 50.3 ms
…
press 19 at 12.47 s: 44.7 ms
press 20 at 13.32 s: 15.2 ms  left out: the app said do not count this press
press 21 at 13.89 s: 39.9 ms
…
press 30 at 19.75 s: 43.6 ms
press 31 at 20.43 s: no_response
press 32 at 21.01 s: may_answer_an_earlier_press
press 33 at 21.52 s: 45.6 ms
…
press 50 at 32.94 s: 43.0 ms
50 presses in the film: 47 timed, 2 refused, 1 left out
latency ms: median 45.5, p95 54.1 (AC-6.2), SD 6.1 (AC-6.3), max 55.6
p95 with the 1 unanswered presses as infinitely late: 54.3 ms
NOT A GATE RESULT YET:
- 1 presses got no answer from the wall
- 1 presses could not be timed, each has its reason above
MAY BE TOO GOOD: 1 of 50 presses got no response or were double: the percentiles leave them out, and if the wall fell behind, later answers may be paired with the wrong press
MAY BE TOO GOOD: 1 of 50 presses could not be timed (each has its reason): the percentiles leave them out
measured in latency-test mode: no tracker ran, its time per frame comes on top
saved latency.json
keep the film: this measurement is not complete
```
- With windows, the last line of the app says `camera frame -> projector window ms` instead of `software ms`.
- `press 20`: the finger came two webcam frames before the LED and made it 33 ms too short. It is left out because the log says so.
- `press 31`: the wall did not answer. The next press is refused too, because its answer may be the late one of press 31. So one
  unanswered press gives two refused ones, two reasons and two lines `MAY BE TOO GOOD`.
- `p95 with the … unanswered presses as infinitely late` is the honest p95 when the wall missed presses. With too many of them it
  is `infinite`.
- App and film number the presses on their own. If one of them missed a press, the numbers after it differ: compare the times.
  Both count seconds from their first press. Only "press at … s of the file" is the time that a video player shows.

### Exit codes (`echo $?`, in PowerShell `$LASTEXITCODE`)
| Code | Meaning |
|---|---|
| 0 | the command finished. **Not** "gate passed": see step 12 |
| 1 | refused, stopped with a reason, or the result file was not written: `livewall g2g: refused: …` |
| 2 | cannot start: wrong option, no file, no webcam, no such screen, no window |
| 130 | you stopped it with Ctrl+C |

## Phone video (`latency/video.py: analyze_video`)
The same analysis from Python (ROIs in pixels of the phone video):
```python
from livewall.latency.video import analyze_video
r = analyze_video("phone.mp4", led_roi=(x, y, w, h), wall_roi=(x, y, w, h), capture_fps=240)
print(r["reason"], r["summary"], r["clock"], r["warnings"], r["refused"], sep="\n")
```
It knows neither the log nor your count: compare `summary["n_presses"]` with it yourself.
- **Capture rate.** Slow motion filmed at 240 fps is often stored as a 30 fps file. If the file says 100 fps or more, its
  own rate counts. Else the tool needs the tag that Android writes, or `--capture-fps`: the rate set on the phone, not the
  one the file shows. If two of these disagree it refuses.
- **Check of the rate.** The wall can only light up on a refresh of the projector. The tool checks this with 11 presses or more
  (13 if they are 5 s apart). A rate twice too high is refused if the webcam runs at 60 fps. With a **webcam at 30 or 15 fps** it
  is not refused, and every latency comes out at half its true value. So a rate given by hand is always `NOT confirmed` and
  `MAY BE TOO GOOD`: check the phone's setting and the webcam's rate. With a webcam at 30 fps the output gives a hint: a 30 Hz
  grid supports the rate, a 60 Hz grid is a reason to doubt it. At 15 fps the grid says nothing. A rate twice too low
  doubles every latency and is only warned about. For a projector that does not run at 60 Hz give `--display-hz`.
- **Pairing.** The answer to a press is the only wall rise before the next press, however late it is. If a press may have got the
  answer to an earlier one, it is refused.
- **Result.** `summary` has n, median, p95, SD, max, the refused presses with their reasons, `unmatched_wall_rises`,
  `clock_confirmed`, `n_warnings` and `may_be_too_good`. With 20 presses or fewer p95 is the largest value.

**What a bad film costs** (error of one latency at 240 fps, simulation, PR #23; no real phone video measured yet):

| Film | p95 error | worst | The tool says so |
|---|---|---|---|
| good file, normal quality | 0.42 ms | 0.46 ms | – |
| compressed again (as by a messenger) | 3.0 ms, noisy picture 4.5 ms | 7.1 ms | **no** |
| pictures now and then repeated, blended (slow motion that the phone calculates) or lost without a gap | 2-6 ms | 7 ms | **no** |
| automatic exposure that reacts to the light | 2 ms | 4.6 ms | **not always** |
| short shutter (a tenth of the frame), not given with `--exposure-ms` | 2.4 ms | 2.8 ms | **no** |
| LED over-exposed (latency too long) | 2.0 ms | 2.2 ms | yes |
| patch lights up within one phone frame (latency too short) | 2.4 ms | 2.5 ms | yes |
| LED shines on the patch, 15 % of the patch's own light (latency too short) | 3.2 ms | 3.4 ms | yes |
| every picture stored twice | 4.5 ms | 4.6 ms | yes |

**Late answers in a row.** If the wall answers several presses in a row later than the next press, some latencies come out far too
short. The tool then says that a press got no answer or was double. Do not judge a gate on such a film: press less often, film again.

## Frame-counter strip (`read_barcode`)
- Only `read_barcode` reads the strip; `analyze_video` does not need it and does not look at it.
- **Film it unmirrored and upright.** Seen mirrored or turned by 180° it is refused as `REVERSED`. Seen mirrored **and**
  turned (upside down like in a water reflection) it looks the same as upright and is read. So a strip that reads does not
  prove that the film is the right way round.
- The counter has 16 bits: it starts again at 0 after 65536 frames, **18.2 min at 60 fps**. Keep a recording shorter
  than that, or compare counters modulo 65536.

## Messages and what to do
### The commands cannot start (exit code 2)
| Message says | Do |
|---|---|
| `there is no screen 1` | projector on, set to "Extend"; choose from the screens it lists, or `--display-pos X,Y` |
| `cannot open webcam 0` | close other programs that use it; try `--webcam 1` |
| `cannot open a window: …` | install the build that the message names. `g2g` also runs without a window if you give both regions |
| `--log does not go with this mode` (or another option) | that option belongs to another mode: see `--help` |
| `there is no file …`, `cannot write …: there is no folder …` | correct the path |
| `… is there already and is not overwritten` | give another name. The old file may belong to another film. If it is `….manifest.json`, its file was moved or deleted |
| `… is left from a session that did not end` | its presses are in there. Give `--log` another name |
| `the projector is in use by …` | another LiveWall command shows something there, and it would be in the film. End that one: the message names it |
| `the visit … has no calibration yet` | `calibrate --run last` first. If an earlier visit is named: use it only if camera and projector were not moved since |
| `somebody renamed the newest visit` | `--run last` knows a folder only by the name that the program gave it. Give the one in the message with `--run "runs/…"` |

### The app during the test (window "LiveWall camera")
The second line says `ready for a press`, `wait`, `the LED is on` or `not ready: …` with the reason. The third line,
`last press: …`, is a remark on the press before; go on when the second line says `ready for a press`. "Press r": see step 4.
ROI: the rectangle round the LED.

| Message says | Meaning | Do |
|---|---|---|
| learning the dark level | it needs 0.25 s of steady picture | LED off, hand away, wait |
| ROI darker now than when it was learnt / got darker than learnt | the LED was on, or a hand was there, at the start; or something is in front of the LED now | take it away; if nothing is there, press `r` |
| ROI stays brighter, presses are not answered | something new in the ROI, or the camera moved | clear the ROI, press `r` |
| lit for more than 1 s | button held, or something bright in the ROI (the patch itself?) | short presses; else move LED and patch apart, press `r` |
| the surroundings changed together with the ROI | camera moved, or a hand | if so, press `r` |
| NOT COUNTED: the ROI got much brighter again during the last press | a finger lit the wall before the LED, or our own light shines on the LED | button away from the LED; else move the patch away from it |
| last press answered one frame late | the LED came on at the end of an exposure: normal once in a while, also with a bright LED. If it comes back often, the LED looks too weak | only then: brighter LED, or webcam closer to it; no lamp shining on the LED; film again |
| LED only … levels above dark / not enough to call the LED on | the LED looks too weak, the next press may be missed | brighter LED, or webcam closer to it; no lamp shining on the LED |
| camera frame before the last press was lost | that answer may be late | press again; if it returns, close other programs on the computer |
| the LED came on again less than 0.3 s after it went off / ROI still bright | presses too close | leave more time |
| ROI nearly white already | an LED cannot be told there | lower the webcam's exposure |
| camera frame changed size | the ROI may be wrong now | start again and draw it again, or press `r` if it still fits |
| `the camera stopped after … frames` (in the terminal, exit code 1) | cable, or another program took the webcam | film again; the presses up to then are saved |
| the LED region is wider than 120 px | too much besides the LED in it | start again, draw it closer |

### The strip (`read_barcode(...).reason`)
| Reason | Do |
|---|---|
| strip reversed: seen mirrored or turned 180 deg | film again without mirror effect and upright; if the film is right, check the projector's rear / ceiling setting |
| no strip found | whole strip in the picture, sharp, larger; do not tilt the phone |
| low contrast between guard cells | no lamp shining on the strip, or less exposure if it is burnt out |
| frame edge not found / not straight / edges do not meet, frame/margin levels do not match, guard cells wrong or ambiguous, parity fails, ambiguous … | normal for a few frames; if most fail: focus, keep reflections and shadows off the strip |
| strips with different codes in one frame | only one strip in the picture (no second screen, no mirror) |

### The film: refused as a whole (`REFUSED: …`, exit code 1)
| Reason | Meaning | Do |
|---|---|---|
| `file_not_found`, `unreadable_file` | wrong path, or not a video | copy the original again |
| `picture_size_changes`, `bad_frame_times` | damaged or edited file | use the original file |
| `led_roi_outside_picture`, `wall_roi_outside_picture` | the ROI does not fit the video | draw it in phone-video pixels, not webcam pixels |
| `hdr_video` | filmed in HDR; the picture is read differently by different OpenCV versions | switch HDR off in the phone's camera settings and film again; converting the file does not help |
| `capture_rate_unknown` | the file does not say how fast it was filmed | give `--capture-fps` |
| `capture_rate_too_low` | filmed below 100 fps | film at 240 fps |
| `capture_fps_contradicts_tag`, `capture_fps_contradicts_file` | your number and the file disagree | check the phone's setting; if the file is right leave `--capture-fps` out |
| `clock_contradicts_refresh` | the clock seems to run at half speed: the rate given is probably twice the real one | give the real rate; for a 120 Hz projector give `--display-hz 120` |
| `uneven_frame_times_in_slowed_file` | normal and slow speed mixed in one file. Not every such export is noticed | use the original file, without a speed change |
| `led_never_lights_up`, `wall_never_lights_up`, `no_led_press` | no light seen in that ROI | check the ROI; film the start with the LED off |
| `led_low_snr`, `wall_low_snr` | flicker or noise as strong as the light | switch off flickering lamps, tighter ROI |
| `response_slower_than_presses` | the wall answers later than the next press; the warning gives the delay | press less often, film again |
| `wall_before_led` | the wall ROI lights before the LED | the two ROIs are swapped, or the LED shines on the patch |
| `bad_capture_fps`, `bad_display_hz`, `bad_exposure`, `unknown_transfer` | an argument makes no sense | correct it |

### The film: one press refused (a reason instead of the ms)
A few are normal: they are left out and counted. If many are refused, film again.

| Reason | Meaning | Do |
|---|---|---|
| `no_response` | the wall did not light before the next press (said first, whatever else is wrong with the press). The percentiles then leave out the worst cases | find out why; do not report p95 without this count |
| `may_answer_an_earlier_press` | a press before it got no answer, so this answer may be a late one | press less often |
| `two_responses` | two wall rises for one press: a late answer, a press the film does not show, or a flash | press less often; brighter LED; nothing else on the patch |
| `led_double_rise` | the button bounced, or two presses within 0.2 s; the second answer may still come | press once, firmly |
| `response_too_early` | the wall ROI got light within 5 ms: that is the LED shining on it | move the LED away from the wall ROI |
| `video_ends_before_response` | filming stopped too soon, or the last press got no answer; not a `MAY BE TOO GOOD` | film 1 s after the last press |
| `frames_dropped_at_led`, `frames_dropped_at_wall` | frames are missing there, in the film or in the copy | copy the original again; if it stays, film again |
| `led_…` / `wall_…` + `no_baseline`, `no_plateau` | too little dark before, or too short a light after | longer pauses, slightly longer presses |
| `led_…` / `wall_…` + `rise_too_slow`, `low_snr` | a fade, or a weak light | check the ROI, lock the exposure |

### The film: `MAY BE TOO GOOD: …` and `warning: …`
**Bold:** `MAY BE TOO GOOD`; do not judge a gate before the cause is checked. The others are plain warnings.

| Warning | Do |
|---|---|
| **the capture rate … was typed in** | check the rate set on the phone, and that the webcam really runs at 60 fps (some slow down in dim light) |
| **nothing confirms the capture rate** | check it; 11 presses or more; give `--display-hz` if the projector is not at 60 Hz |
| **… presses got no response or were double** | see `no_response` and `led_double_rise` |
| **… presses could not be timed** | one unanswered press usually gives this entry too (see `press 31` in the example). The others have their reasons in the list of presses; they are not in p95, and may have been the slowest. Film again if there are many |
| **the slowest answer took …, the median is …** | more than 100 ms apart: the wall fell behind, or the webcam slowed down. The message gives the time of that press in the file: look at it there. More light for the webcam, press less often, film again |
| **… wall rises answer no press** | brighter LED, tighter ROI; nothing else may light the patch |
| **presses too evenly spaced** | press at uneven intervals |
| **wall lights up within one frame** | the latency can be too short by the amount shown: add it before comparing with the gate |
| **the LED only ever lights up on every 2. (3., 4.) picture** | the file holds copies of pictures: use the original file, filmed at a real 240 fps. Presses made by a machine at an even beat can give the same message |
| **… % of the region's step is light of the other** | shade one from the other, or move them apart |
| **the region changes by only … grey levels** | draw the ROI tightly round the LED / inside the patch; brighter LED |
| **wall region over-exposed** | lower the phone's exposure |
| **LED and patch at different heights** | film them level (rolling shutter shifts every latency) |
| **no colour tag in the file** | use the original file; if it is the original and not HDR, `--transfer bt709` (latencies else up to about 2.5 ms short) |
| led region over-exposed | lower the phone's exposure (latencies are too long) |
| wall on a grid of half the refresh | normal with a 30 fps webcam; else check `--capture-fps` |
| the lit patch changes along the film | lock the exposure, film again |
| … of … frames were read | normal for a film trimmed on the phone; else copy the file again |

### The film: your count and the log (lines that begin with `-`)
| Line | Do |
|---|---|
| `--presses` … was not given | run it again with your own count |
| … presses were made, the film shows … | fewer in the film: LED too weak in the film, two presses run together, or filming stopped too soon. More: something else flashed in the LED region, or a counting mistake. Film again if you cannot explain it |
| at least 50 presses are needed | film again with more presses |
| `--log` was not given | run it again with the file that the app wrote. Without it nobody knows whether a finger came before the LED |
| the log does not fit this film | wrong `presses.json`, fewer than 3 presses, presses too evenly spaced, or more than a fifth of its presses were made before or after the film (`n` not pressed). Nothing was left out, so presses with a finger may be in the numbers: no gate result |
| no log of this visit fits this film | the same for each log of the visit, with its reason. Perhaps the film is from another visit: `--run runs/…` |
| the log is what a session kept that did not end | you gave `….unfinished.json`. One more press may be missing: the owner decides |
| the log is not the file that the app wrote | somebody changed it, or it is another file with this name. No gate result |
| the log does not know … presses of the film | the app was started, or `n` was pressed, after the film had begun; or the app did not see these presses. Whether a finger came before the LED is not known for them: no gate result. Press `n` before the first press of the film |
| the log has … presses that the film does not show | a hand hid the LED from the phone, or the app took something else for a press. Look at that time in the film. Presses before the first or after the last one of the film are normal and not reported. So is a press that the webcam saw late: it is one slow press |
| how fast the film was made is not known | give the rate set on the phone, `--capture-fps 240`, as in step 11 |
| the film's clock is not confirmed | the presses do not show whether the capture rate is right: check the rate set on the phone; 11 presses or more; `--display-hz` if the projector is not at 60 Hz |
| no press was timed | the two regions are swapped or beside the LED and the patch: draw them again. Fewer than 2 timed presses have no SD |
| too many presses left out | more than one in ten: button away from the LED, or patch away from it; film again |
| … presses got no answer, … could not be timed | see `press 31` in the example, and the table of reasons above |

If the result file was not written, or another program took its name in the meantime, a `WARNING` says so and where the result is.

## Accuracy
At 240 fps onset uncertainty is about ±4.2 ms per edge [Warburton 2022, doi:10.3758/s13428-022-01983-5];
Gray-coded optical markers reach < 1 ms [Billeter 2016, doi:10.1109/ISMAR-Adjunct.2016.0072].
Cross-check one session with a second method (photodiode or a second camera), as recommended by
[Penner 2026, doi:10.1145/3811335]. The analyzer is validated in simulation by AC-3.3/AC-3.4.
The whole path, `app --g2g` and `g2g --video`, was checked on simulated films (QC of PR #29 and #30). In four films without a mistake
and one with a few, median and p95 came out at most about 2 ms from the true ones. In a film with several unanswered presses p95 came
out 8 ms too short, and the output said `NOT A GATE RESULT YET`. An early finger at every press is not noticed (step 1). A real film
can be worse: see *What a bad film costs* and step 13.

## Report
Distribution (P50/P95/SD) per condition, separately for movement onset, steady motion, reversals
and impacts — prediction can hide steady-state lag but overshoot at stops [Warburton 2022].
Spatial registration is measured separately against the physical object (static and moving).
