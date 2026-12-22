# Measuring end-to-end latency (hardware phase, M6)

Software timestamps miss camera exposure/readout/USB and projector processing/scan-out, so the
number that matters is measured optically.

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
**What works today:** the analysis of a finished film with the Python call under *Phone video*. **What needs the command line,
which is not written yet:** `app --g2g` (steps 3, 4 and 8, with a way to show its message and to call `relearn()`) and
`g2g --video` (step 10). Gates and equipment: `docs/HARDWARE_RUNBOOK.md`. If a step is refused, see *Messages and what to do*.

Our own judgement, not tried on a real phone: lock the focus, copy by cable, close other programs, check the projector's rear /
ceiling setting, keep reflections off the strip.

**Set up**
1. Fix the LED beside the projected picture, at the height of the white answer patch. It must not be in the
   patch or in the frame-counter strip. The patch appears on the side of the wall away from the LED.
   **Put the button on wires, away from the LED.** A finger that reaches the LED region one webcam frame before the LED makes
   every latency one frame too short (16.7 ms at 60 fps, 33 ms at 30 fps), and the small spread hides it. The LED must
   be at least 4 px wide in the webcam picture.
2. Switch off lamps that flicker, but keep **good light for the webcam**: in low light some webcams slow down or skip
   pictures, and answers can then come over 100 ms late. Do not move the webcam, the LED or a lamp after this.
3. LED **off**, no hand near it. Start `python -m livewall app --g2g --led-roi x,y,w,h --display 1` (needs the command line;
   the ROI is round the LED, in webcam pixels). The app first learns how the dark LED looks.
4. Press once: the patch must light up and go dark again with the LED. If the app gives a message, do what
   it says. If it asks for `relearn()`: LED off, hand away, then relearn.

**Film**

5. Phone on its tripod, sideways (landscape) and upright, back camera, no mirror effect. LED, patch and strip in
   one shot, LED and patch at the same height in the picture. The LED must not shine on the patch.
6. Slow motion at **240 fps, in SDR**: switch HDR (HLG, Dolby Vision, HDR10) off in the camera app. Lock
   exposure and focus. LED and patch must not be burnt out to plain white.
7. Start filming with the LED off. Press the button **at least 50 times** by hand and **count the presses**: short presses,
   at least 0.5 s apart, at **uneven** intervals, and never less than 0.3 s dark between two presses. Film 1 s more after the
   last one. With 10 presses or fewer the tool cannot tell that the film holds every picture twice.
8. If the app gave a message during the presses, fix the cause and film again.
9. Copy the phone's **original file** by cable. A messenger or a video editor compresses it again.

**Analyse**

10. Today: the Python call below. With the command line: `python -m livewall g2g --video phone.mp4 --led-roi … --wall-roi …`.
    Both ROIs are in pixels of the **phone video**: one tight round the LED (little dark in it), one inside the white patch.
11. If it answers `capture_rate_unknown`, the file does not say how fast the phone filmed. Give the rate you
    set on the phone (`capture_fps` = 240). Never guess it: a wrong rate gives a wrong latency.
12. Use the numbers only if there is no `reason`, `summary["may_be_too_good"]` is empty and `summary["n_presses"]` is the
    number of presses you counted. Each entry of the list says why a latency may be shorter than the true one: remove the
    cause and film again, or check it and write down how. A press the film does not show can go unnoticed; only your
    count finds it. Also write down how many presses were refused and why, next to p95 and SD.
13. An empty list does not mean exact: the tool cannot see how the projector's own light rises. A DLP projector with a
    colour wheel makes the latencies 2-3 ms too short, other rises up to about 4 ms (simulation, PR #23). If p95 passes its gate by
    less than that, it is not proven. This holds for 240 fps: at 120 fps single presses can be up to 8.5 ms too short.

## Phone video (`latency/video.py: analyze_video`)
Works today, from Python (ROIs in pixels of the phone video):
```python
from livewall.latency.video import analyze_video
r = analyze_video("phone.mp4", led_roi=(x, y, w, h), wall_roi=(x, y, w, h), capture_fps=240)
print(r["reason"], r["summary"], r["clock"], r["warnings"], r["refused"], sep="\n")
```
- **Capture rate.** Slow motion filmed at 240 fps is often stored as a 30 fps file. If the file says 100 fps or more, its
  own rate counts. Else the tool needs the tag that Android writes, or `capture_fps`: the rate set on the phone, not the
  one the file shows. If two of these disagree it refuses.
- **Check of the rate.** The wall can only light up on a refresh of the projector. With 8 presses or more the tool checks this.
  A rate twice too high is refused if the webcam runs at 60 fps. With a **webcam at 30 or 15 fps** the film cannot show
  the mistake: every latency comes out at half its true value. So a rate given by hand is never `clock_confirmed` and is
  always on the `may_be_too_good` list: check the phone's setting and the webcam's rate. A rate twice too low doubles every
  latency and is only warned about. For a projector that does not run at 60 Hz give `display_hz`.
- **Pairing.** The answer to a press is the only wall rise before the next press, however late it is. If a press may have got the
  answer to an earlier one, it is refused.
- **Result.** `summary` has n, median, p95, SD, max, the refused presses with their reasons, `unmatched_wall_rises`,
  `clock_confirmed`, `n_warnings` and `may_be_too_good`. With fewer than 20 presses p95 is the largest value.

What a bad film costs (error of one latency at 240 fps, simulation, PR #23; no real phone video measured yet):

| Film | p95 error | worst | The tool says so |
|---|---|---|---|
| good file, normal quality | 0.42 ms | 0.46 ms | – |
| compressed again (as by a messenger) | 3.0 ms, noisy picture 4.5 ms | 7.1 ms | **no** |
| automatic exposure that reacts to the light | 0.5 ms | 2.7 ms | **not always** |
| short shutter (a tenth of the frame), not given to the tool | 2.4 ms | 2.8 ms | **no** |
| LED over-exposed (latency too long) | 2.0 ms | 2.2 ms | yes |
| patch lights up within one phone frame (latency too short) | 2.4 ms | 2.5 ms | yes |
| LED shines on the patch, 15 % of the patch's own light (latency too short) | 3.2 ms | 3.4 ms | yes |
| every picture stored twice | 4.5 ms | 4.6 ms | yes |

**Late answers in a row.** If the wall answers several presses in a row later than the next press, some latencies can come out far too short.
The tool then says that a press got no answer or was double. Do not judge a gate on such a film: press less often and film again.

## Frame-counter strip (`read_barcode`)
- Only `read_barcode` reads the strip; `analyze_video` does not need it and does not look at it.
- **Film it unmirrored and upright.** Seen mirrored or turned by 180° it is refused as `REVERSED`. Seen mirrored **and**
  turned (upside down like in a water reflection) it looks the same as upright and is read. So a strip that reads does not
  prove that the film is the right way round.
- The counter has 16 bits: it starts again at 0 after 65536 frames, **18.2 min at 60 fps**. Keep a recording shorter
  than that, or compare counters modulo 65536.

## Messages and what to do
### The app during the test (`G2GResponder.reason`; shown once the command line exists)
| Message says | Meaning | Do |
|---|---|---|
| learning the dark level | it needs 0.25 s of steady picture | LED off, hand away, wait |
| ROI darker than when it was learnt | the LED was on, or a hand was there, at the start | LED off, hand away, `relearn()` |
| ROI stays brighter, presses are not answered | something new in the ROI, or the camera moved | LED off, clear the ROI, `relearn()` |
| lit for more than 1 s | button held, or something bright in the ROI (the patch itself?) | short presses; else move LED and patch apart, `relearn()` |
| the surroundings changed together with the ROI | camera moved, or a hand | if so, `relearn()` |
| last press answered one frame late | the LED looks too weak | brighter LED, or webcam closer to it; no lamp shining on the LED; film again |
| LED only … levels above dark / not enough to call the LED on | same, the next press may be missed | same |
| camera frame before the last press was lost | that answer may be late | press again; if it returns, close other programs on the computer |
| press less than 0.3 s after the one before / ROI still bright | presses too close | leave more time |
| ROI nearly white already | an LED cannot be told there | lower the webcam's exposure |
| camera frame changed size | the ROI may be wrong now | draw it again, or `relearn()` if it still fits |

### The strip (`read_barcode(...).reason`)
| Reason | Do |
|---|---|
| strip reversed: seen mirrored or turned 180 deg | film again without mirror effect and upright; if the film is right, check the projector's rear / ceiling setting |
| no strip found | whole strip in the picture, sharp, larger; do not tilt the phone |
| low contrast between guard cells | no lamp shining on the strip, or less exposure if it is burnt out |
| frame edge not found / not straight / edges do not meet, frame/margin levels do not match, guard cells wrong or ambiguous, parity fails, ambiguous … | normal for a few frames; if most fail: focus, keep reflections and shadows off the strip |
| strips with different codes in one frame | only one strip in the picture (no second screen, no mirror) |

### The video: refused as a whole (`reason`)
| Reason | Meaning | Do |
|---|---|---|
| `file_not_found`, `unreadable_file` | wrong path, or not a video | copy the original again |
| `picture_size_changes`, `bad_frame_times` | damaged or edited file | use the original file |
| `led_roi_outside_picture`, `wall_roi_outside_picture` | the ROI does not fit the video | draw it in phone-video pixels, not webcam pixels |
| `hdr_video` | filmed in HDR; the picture is read differently by different OpenCV versions | switch HDR off in the phone's camera settings and film again; converting the file does not help |
| `capture_rate_unknown` | the file does not say how fast it was filmed | give `capture_fps` |
| `capture_rate_too_low` | filmed below 100 fps | film at 240 fps |
| `capture_fps_contradicts_tag`, `capture_fps_contradicts_file` | your number and the file disagree | check the phone's setting; if the file is right leave `capture_fps` out |
| `clock_contradicts_refresh` | the clock seems to run at half speed: the rate given is probably twice the real one | give the real rate; for a 120 Hz projector give `display_hz=120` |
| `uneven_frame_times_in_slowed_file` | normal and slow speed mixed in one file. Not every such export is noticed | use the original file, without a speed change |
| `led_never_lights_up`, `wall_never_lights_up`, `no_led_press` | no light seen in that ROI | check the ROI; film the start with the LED off |
| `led_low_snr`, `wall_low_snr` | flicker or noise as strong as the light | switch off flickering lamps, tighter ROI |
| `response_slower_than_presses` | the wall answers later than the next press; the warning gives the delay | press less often, film again |
| `wall_before_led` | the wall ROI lights before the LED | the two ROIs are swapped, or the LED shines on the patch |
| `bad_capture_fps`, `bad_display_hz`, `bad_exposure`, `unknown_transfer` | an argument makes no sense | correct it |

### The video: one press refused (`refused`)
A few are normal: they are left out and counted. If many are refused, film again.

| Reason | Meaning | Do |
|---|---|---|
| `no_response` | the wall did not light before the next press (said first, whatever else is wrong with the press). The percentiles then leave out the worst cases | find out why; do not report p95 without this count |
| `may_answer_an_earlier_press` | a press before it got no answer, so this answer may be a late one | press less often |
| `two_responses` | two wall rises for one press: a late answer, a press the film does not show, or a flash | press less often; brighter LED; nothing else on the patch |
| `led_double_rise` | the button bounced, or two presses within 0.2 s; the second answer may still come | press once, firmly |
| `response_too_early` | the wall ROI got light within 5 ms: that is the LED shining on it | move the LED away from the wall ROI |
| `video_ends_before_response` | filming stopped too soon, or the last press got no answer; not on the `may_be_too_good` list | film 1 s after the last press |
| `frames_dropped_at_led`, `frames_dropped_at_wall` | frames are missing there, in the film or in the copy | copy the original again; if it stays, film again |
| `led_…` / `wall_…` + `no_baseline`, `no_plateau` | too little dark before, or too short a light after | longer pauses, slightly longer presses |
| `led_…` / `wall_…` + `rise_too_slow`, `low_snr` | a fade, or a weak light | check the ROI, lock the exposure |

### The video: warnings (`warnings`)
**Bold:** also in `summary["may_be_too_good"]`; do not judge a gate before the cause is checked.

| Warning | Do |
|---|---|
| **the capture rate … was typed in** | check the rate set on the phone, and that the webcam really runs at 60 fps (some slow down in dim light) |
| **nothing confirms the capture rate** | check it; 8 presses or more; give `display_hz` if the projector is not at 60 Hz |
| **… presses got no response or were double** | see `no_response` and `led_double_rise` |
| **… presses could not be timed** | one unanswered press usually gives this entry too: the press after it is refused as `may_answer_an_earlier_press`. For the others see their reasons under `refused`; they are not in p95, and it may have been the slowest ones. Film again if there are many |
| **the slowest answer took …, the median is …** | more than 100 ms apart: the wall may have fallen behind, or the webcam skipped or slowed down (low light). The message gives the time of that press in the file: look at it there. More light for the webcam, press less often, film again |
| **… wall rises answer no press** | brighter LED, tighter ROI; nothing else may light the patch |
| **presses too evenly spaced** | press at uneven intervals |
| **wall lights up within one frame** | the latency can be too short by the amount shown: add it before comparing with the gate |
| **the LED only ever lights up on every 2. (3., 4.) picture** | the file holds copies of pictures: use the original file, filmed at a real 240 fps. Presses made by a machine at an even beat can give the same message |
| **… % of the region's step is light of the other** | shade one from the other, or move them apart |
| **the region changes by only … grey levels** | draw the ROI tightly round the LED / inside the patch; brighter LED |
| **wall region over-exposed** | lower the phone's exposure |
| **LED and patch at different heights** | film them level (rolling shutter shifts every latency) |
| **no colour tag in the file** | use the original file; if it is the original and not HDR, `transfer='bt709'` (latencies else up to about 2.5 ms short) |
| led region over-exposed | lower the phone's exposure (latencies are too long) |
| wall on a grid of half the refresh | normal with a 30 fps webcam; else check `capture_fps` |
| the lit patch changes along the film | lock the exposure, film again |
| … of … frames were read | normal for a film trimmed on the phone; else copy the file again |

## Accuracy
At 240 fps onset uncertainty is about ±4.2 ms per edge [Warburton 2022, doi:10.3758/s13428-022-01983-5];
Gray-coded optical markers reach < 1 ms [Billeter 2016, doi:10.1109/ISMAR-Adjunct.2016.0072].
Cross-check one session with a second method (photodiode or a second camera), as recommended by
[Penner 2026, doi:10.1145/3811335]. The analyzer is validated in simulation by AC-3.3/AC-3.4.

## Report
Distribution (P50/P95/SD) per condition, separately for movement onset, steady motion, reversals
and impacts — prediction can hide steady-state lag but overshoot at stops [Warburton 2022].
Spatial registration is measured separately against the physical object (static and moving).
