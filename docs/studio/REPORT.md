# Studio: what was measured on the computer on which it was made

Not a gate, not a measurement of LiveWall, and nothing about a laptop with a graphics card, a webcam, a projector or a class.
Repeat it on another computer with the commands below, with the Python of `.venv-studio`; each writes a JSON file with the machine, versions,
command and clock.

**Machine.** A virtual computer: Linux 6.18, 4 cores (x86_64) without a graphics card, Python 3.11.18, NumPy 2.4.6, opencv-contrib-python
5.1.0.95, moderngl 5.13.0, glfw 2.11.1, mediapipe 0.10.32. Windows are those of a virtual screen (Xvfb, 1366 × 768). "OpenGL" is Mesa's
llvmpipe here: the processor does the work of a graphics card.

**Version.** `camera` and the three sections after it: the code of #69 (`livewall/studio/inputs` and `tracking.py` as committed there). `pace` and the 30 minutes with OpenGL: the scenes as merged with #67. The rest: commit 303c8cb of #68, where only `orbits`
differs, in what is written beside a hand and near the escape speed. Seeds 1 to 3, written traces of the scenes (`rehearsal` in each file), nothing recorded.

**Round 6.** What counts as "from the camera to the picture" changed with this round, and so did the rule for a silent source. Those two sections have
new numbers, each with the commit it was measured at. Numbers from up to 853c0ad stay here as they were and say so. They are not to be compared
with the new ones. Every result file names its commit, and whether the tree was changed (`revision`).
**What is true of the candidate of round 6 (3ea8f77b) stands in one place, near the end: "The candidate of round 6".** Everything before it is how that state was reached, each number with its own commit.

**Clock.** "Real time": the clock of the computer. "Accelerated": time of the scene, as fast as the processor can.

## Against the targets of the order

| Target | Here | Result |
|---|---|---|
| A visible answer near the hand within 2 pictures, against the same seed without a hand | picture 1 in every scene, 3 seeds each | met (written traces) |
| 60 pictures/s at 1280 × 720 | 12 to 26 with OpenGL in the highest step | **missed on this machine** |
| Lower tier: 30 pictures/s, 95 % of the gaps ≤ 40 ms | lowest step, OpenGL: 31 to 52; 95 % of the gaps ≤ 24 to 35 ms, `garden` 48 ms. Processor alone: 14 to 24 up to #76, since #77 35 to 55 with 25 to 38 ms in `light`, `field` and `waves`, 29.9 to 52 with 28 to 55 ms in the others | without a camera **and without a window for the wall**, on the virtual display of those runs: met in six scenes with OpenGL, missed in `garden`; since #77 met with the processor alone in `light`, `field`, `waves`, `orbits` and `symmetry`, missed in `shoal` and `garden`. On the desktop with two outputs of #79, still without a wall, not everywhere: `waves` with the processor alone in one of three runs, with OpenGL `waves` in two of three (40.6 ms in the third) and `field` in none. **Missed with a window that fills a wall of 1920 × 1080** (21 to 36 pictures/s, two of 18 trials kept both limits, below "With a window that fills the wall's screen"). With two hands in front of a camera (2239208, two runs, below "From the camera to the picture"): 25 to 39 pictures/s, 95 % 34 to 50 ms; both limits kept in both runs only by `light` and `orbits`, in one of two by `waves`, `shoal` and `symmetry`, in none by `field` and `garden`. In a slower hour (bfa7099) 17 to 29, all missed |
| Camera picture → our picture submitted, p95 ≤ 80 ms | 2239208, only pictures whose hands were used: two hands 91 to 128 ms, body 101 and 108 ms; in a slower hour (bfa7099) 135 to 185 and 138 ms. Up to 853c0ad, another count: two hands 114 to 150 ms, one hand 123 ms, body 91 to 116 ms | **missed on this machine**, by either count |
| Hand of a silent source gone ≤ 250 ms after its last answer | 2239208: 217 ms at 60 pictures/s; 220 to 252 ms where the processor draws as fast as it can (bfa7099, a slower hour: up to 272) | met at normal rates, missed by up to one picture when drawing is that slow |
| No hand is used that is older than 250 ms, counted from its camera picture (round 6) | 2239208: the oldest at its first use 179 ms with answers that come 150 ms late, 126 ms with the real model; an older one is dropped by rule (`AGE` in `livewall/studio/hub.py`) | met: a rule of the program, tested with written clocks and here |
| Every scene 20 times, no growth | memory after 20 rounds is that after 4 rounds, to 0.2 MB, in all 7 scenes; 1 thread of Python, 4 handles | met (accelerated) |
| 30 minutes, mixed scenes, without a graphics card | once with each renderer: no fault, no number that is not finite, no growth of memory after 5 minutes, threads of Python, handles and textures constant | met |

## Answer to a hand
```
python tools/studio_report.py response
```
Two runs from one seed, 960 × 540 drawn by the processor, 60 pictures/s of scene time (accelerated). The hand comes in; the first picture in which
at least 40 pixels differ by more than 6 grey levels from the run without a hand, and how far from the hand (in heights of the picture) the
middle of all that changed is.

| Scene | Picture | Distance, seeds 1, 2, 3 |
|---|---|---|
| field | 1 | 0.003, 0.003, 0.003 |
| waves | 1 | 0.004, 0.002, 0.002 |
| light | 1 | 0.002, 0.002, 0.002 |
| orbits | 1 | 0.009, 0.009, 0.011 |
| shoal | 1 | 0.004, 0.008, 0.005 |
| symmetry | 1 | the whole outline of the body |
| garden | 1 | 0.104, 0.105, 0.104 (the sun lights the forest beside it too) |

This says that the program answers at once. How long light takes to follow a real hand on a real wall can only be filmed: `docs/STUDIO.md`, section 8.

## Pictures per second
```
python tools/studio_report.py pace --renderer cpu
python tools/studio_report.py pace --renderer gl
```
15 s of each scene's own trace in real time, the whole program with the panel of the operator, nothing else running. "Highest" and "lowest" are
the first and the last of the four steps between which the program moves by itself. The picture is 1280 × 720 in all of them. In the lowest one
the light is computed at half the width and height, with a sixth of the particles and without the soft glow; words and lines stay sharp.
(With the processor alone up to #76: at half the width and height in every step. See "Drawn by the processor alone" below.)
The table is from the code of #67. As before, the command leaves out a warm-up of 2 s (`camera`: 4 s, the model has to wake up). Since round 6 it also gives
the warm-up, changes of the quality and standstills their own rows, says how long it really measured and whether somebody ended the run before its time, and
writes `null` and why where there are too few samples for a percentile.
Each cell: pictures per second; gap between two pictures at 50 % / 95 % / 99 % / longest, in ms.

| Scene | OpenGL, highest | OpenGL, lowest | Processor, lowest |
|---|---|---|---|
| field | **12**; 67 / 118 / 124 / 125 | **38**; 25 / 32 / 34 / 53 | **16**; 63 / 77 / 84 / 113 |
| waves | **18**; 53 / 62 / 69 / 100 | **46**; 21 / 27 / 30 / 66 | **17**; 49 / 90 / 101 / 128 |
| light | **26**; 38 / 47 / 50 / 54 | **52**; 19 / 24 / 27 / 29 | **18**; 51 / 83 / 86 / 97 |
| orbits | **19**; 51 / 59 / 62 / 63 | **49**; 20 / 26 / 29 / 30 | **21**; 38 / 76 / 81 / 84 |
| shoal | **18**; 55 / 69 / 73 / 277 | **39**; 25 / 35 / 39 / 261 | **16**; 51 / 93 / 105 / 325 |
| symmetry | **18**; 56 / 64 / 68 / 70 | **42**; 24 / 29 / 32 / 36 | **20**; 42 / 76 / 85 / 98 |
| garden | **12**; 75 / 112 / 120 / 182 | **31**; 30 / 48 / 51 / 114 | **20**; 38 / 134 / 139 / 209 |

- The longest gap of `shoal` (a quarter of a second) is the moment before its question: the program plays the next two seconds several times, with and without the hand.
- Without drawing, a picture costs the scenes 1 to 7 ms of this processor. The rest is the work that a graphics card would do.
- With the processor alone `field` in the highest step makes 3 pictures/s. The program does not choose that by itself: it begins low there.

### Drawn by the processor alone, since #77
```
python tools/studio_report.py profile --renderer cpu --scene light --tiers 1,4
python tools/studio_report.py pace --renderer cpu --scene light --tiers 1,3,4 --seconds 10
```
This is for a computer without OpenGL 3.3. `profile` said that in the lowest step 33 to 50 of the 44 to 68 ms for a picture of the three first lessons went into drawing it, and
that `light` and `waves` were no quicker there than in the highest: only the number of particles followed the step, the light was always computed for
640 × 360 points, with the glow. With that repaired most was left in what lies over the light while a question is on the wall (timed list by list): 20 to 45 ms for plates and lines, about nine
of ten of them exactly those of the picture before. Two changes:

- The light follows the step as with OpenGL: 640 × 360 points in the two highest, 480 × 270 in the third, 320 × 180 and no glow in the lowest. That can be seen: edges of light are softer and small
  dots coarser. All words, numbers, arrows, choices and the rings at the hands are drawn at the full 1280 × 720 in every step, as before. What is drawn as light becomes coarser with it, also where it
  means something: the rims that say which lamp it is in `light` (rays, beads, two waves), the grid in `field`, the water in `waves`, the axis in `symmetry`, the stems in `garden`. On a screen all of
  it can still be told apart (the author and the two independent looks, none of them a person); from the back of a room it is not tried.
- What lies over the light and stands still is computed once and kept as long as every picture has it. What moves is drawn as before, but only in the part that it lies in.

Every picture of two rounds in all seven scenes, at two sizes of the picture (7,938 pictures, seeds 1 to 3), was drawn by the old and the new code, with as many points of light in both: in every scene
at least 99.6 % of the values are the same, nearly all others differ by 1 of 255, at the edges of lines by 11 at most. The independent qc drew 11,760 others (other seeds, keys by chance): 15 at most, in one pixel, nothing missing, doubled or left over.
One difference was a mistake of the old way: a colour brighter than 1, as on a planet that is lit, went round and came out dark in that colour (1.004 as 0, 1.4 as 0.4). Now it stays at the
brightest value.

Old and new in turn (old, new, old, new, …), nothing else running, 2026-12-27. Old: 8f5af09 (measured in its twin efeb047, the same tree), new: ced1936. First the command itself, with the
written lesson from exploring to the last page and round again; it chose the lowest step by itself. Three runs each, pictures per second; 95 % of the gaps, ms:
```
python -m livewall studio --renderer cpu --scene light --input script --seconds 30
```

| Scene | Old | **New** |
|---|---|---|
| light | 20, 17, 21; 88, 114, 85 | **51, 55, 55; 28, 25, 26** |
| field | 16, 14, 17; 86, 105, 89 | **44, 47, 46; 31, 27, 28** |
| waves | 16, 16, 17; 97, 96, 95 | **35, 37, 38; 38, 34, 33** |

Then every step with `pace`, 10 s each, three runs (the four scenes that are on trial: one):

| Scene | Lowest step, old → **new** | Third step, old → new | Highest step, old → new |
|---|---|---|---|
| light | 19 to 21; 64 to 77 → **51 to 55; 25 to 28** | 19 to 21; 66 to 78 → 37 to 39; 33 to 39 | 20 to 21; 65 to 76 → 25 to 26; 49 to 52 |
| field | 16; 80 to 88 → **39 to 40; 33 to 34** | 8 to 9; 153 to 161 → 15 to 18; 100 to 125 | 3; 420 to 442 → 3; 404 to 435 |
| waves | 17 to 18; 92 to 99 → **35 to 38; 31 to 37** | 17 to 18; 92 to 94 → 21 to 22; 52 to 62 | 16; 97 to 100 → 17 to 18; 63 to 71 |
| orbits | 24; 76 → **52; 28** | | |
| shoal | 19; 98 → **29.9; 55** | | |
| symmetry | 22; 83 → **40; 37** | | |
| garden | 23; 123 → **37; 42** | | |

So in these runs, without a window for the wall, the three first lessons kept 30 pictures a second and 40 ms in the lowest step, in which the program begins with this renderer and which it does not leave by itself. No camera, no
trials of 120 s, no window on a wall: not the pilot's measurement. `waves` has little room: in one of five further runs of the command by the independent qc 95 % of the gaps were at 41 ms, in the other four at
32 to 35, and on another virtual desktop (#79, below) `waves` missed the 40 ms in all three runs of this code and in two of three of the next.

**What was wrong at first:** the first version of #77 reached only the measuring tool. The program never told its window at which step it begins, and this renderer stays where it began, so the
command drew as much light as before while `pace` showed two to three times the speed. The independent review and the qc found it by running the command. Now the program tells it, a test goes through
the command, and the first table above is of the command.

**What did not work:** drawing the light in four bands, one on each core. The numbers were the same, and it was slower, three runs in turn: `light` 21 → 18 to 20, `waves` 16 to 19 → 12 to 13
pictures a second. It is not in the program.

### With a window that fills the wall's screen
All speeds above are without a window for the wall. The pilot has one, so this was measured before the candidate was fixed (#79): a desktop with two outputs (Xorg with its dummy driver, 1366 × 768 for the
laptop beside the wall, openbox), the wall's window looked at from outside once in every run, and by the new code in every trial: it filled its screen. The same four cores draw the pictures, both windows and the screens. With the
processor alone and the wall of 1920 × 1080 the laptop's window stood partly under the wall's (357 of its 1240 columns) and partly below its screen, in old and new alike.
```
python tools/studio_report.py pilot --renderer cpu --seconds 20 --trials 1 --display 1
```
Two savings where there is no graphics card, without a change of a value on the wall: one buffer serves all pictures, and the picture is brought to size directly in it, where each had a new one of 3 to 6 MB and
one copy more (1.3 → 0.7 ms a picture at 1366 × 768, 4.4 → 1.1 ms at 1920 × 1080); the small picture on the laptop is shrunk with `INTER_LINEAR`, which looks the same there (2.1 → 0.4 ms, with or without a wall).

Old (9aa8706b, the same tree as c41e5f0a) and new (b660948) in turn, three runs each, nothing else running. Pictures per second; 95 % of the gaps, ms:

| Processor alone | Old | **New** |
|---|---|---|
| light, wall 1920 × 1080 | 25.9, 25.6, 26.7; 54, 53, 52 | **33.8, 36.0, 34.2; 44, 39.8, 41** |
| field, wall 1920 × 1080 | 22.0, 24.9, 23.1; 68, 55, 57 | **29.2, 34.6, 30.5; 47, 38.8, 46** |
| waves, wall 1920 × 1080 | 20.8, 22.0, 22.0; 62, 58, 60 | **24.9, 27.9, 25.2; 53, 45, 51** |
| light, wall 1366 × 768 | 32.4, 34.0, 30.4; 42, 40.0, 47 | **40.1, 40.7, 34.5; 36, 35, 43** |
| field, wall 1366 × 768 | 28.4, 29.5, 25.3; 49, 48, 59 | **35.8, 35.1, 29.0; 38.4, 38.2, 51** |
| waves, wall 1366 × 768 | 24.7, 25.9, 22.2; 52, 49, 59 | **27.2, 29.3, 28.2; 49, 46, 48** |
| light, no wall | 44.1, 42.7, 41.9; 33, 35, 35 | **52.0, 50.5, 45.2; 28, 29, 34** |
| field, no wall | 35.7, 37.9, 36.9; 39.3, 35, 39.3 | **46.6, 41.6, 39.5; 29, 33, 37** |
| waves, no wall | 32.4, 30.5, 27.5; 40.1, 42, 49 | **33.4, 34.2, 29.96; 40.8, 38, 43** |

More pictures per second in all 27 pairs; the 95 % of the gaps are shorter in 26 (`waves` without a wall, first run: 40.1 → 40.8).

| OpenGL, begun in the highest step as the program does (new code; what draws is the same as before) | No wall | Wall 1920 × 1080 |
|---|---|---|
| light | 40.7, 41.5, 39.1; 33, 31, 35 | 29.8, 24.6, 26.8; 43, 54, 47 |
| field | 30.6, 31.8, 29.4; 45, 41, 45 | 25.2, 21.0, 23.1; 48, 59, 53 |
| waves | 36.7, 32.8, 32.1; 35, 39, 41 | 26.0, 26.8, 23.2; 47, 46, 54 |

Counting begins after 10 s. `field` and `waves` were in the lowest step by then. `light` was not: with a wall it fell to it only after 19 s, so that half of what is counted is the step above, and without a wall in one of
three runs. So the row of `light` compares different steps, and does not say what `light` does with a wall in the lowest one.

**So on this computer a wall of 1920 × 1080 costs 20 to 30 % of the speed (1366 × 768: 13 to 22 %; without the row of `light` with OpenGL), and the pilot's 30 pictures/s with 95 % of the gaps within 40 ms are missed with it:** at 1920 × 1080 two of nine trials keep both with the
processor alone and none of nine with OpenGL, at 1366 × 768 four of nine. "OpenGL" is here a program on the same cores (llvmpipe): it says nothing about a graphics card,
which nobody has measured. Whether a Windows laptop with a projector keeps the limits is **not known**. That is what the pilot on the real computer is for. Trials of 20 s, not the pilot's three of 120 s.

**What was wrong at first:** the first numbers of this pull request were taken without a window manager. OpenCV called its window for the wall full screen, but it was 400 × 225 on the screen, and with
OpenGL there was none at all, from which it had been concluded that a wall costs nothing there. Both independent looks found it; nothing of it is kept here. `pilot` had called the small window clean.
Now the note of every measurement says what the wall's window really takes, and a trial is inconclusive if it leaves more than 2 % of its screen free. It does not see whether another window covers the
wall's or whether that was minimized (tried by the qc on Linux: such a trial is still called clean), so somebody has to look at the wall during the trial.

## From the camera to the picture
```
python tools/studio_report.py camera --picture a_photo_with_a_licence.jpg
```
A still photograph played as a webcam with 30 pictures/s; the real landmark models of MediaPipe; the real tracker; real windows. Not a real
camera: its own delay, its blur and a dark room are missing.

### Since round 6: only what was used has a delay
Up to 853c0ad the newest answer of the model gave a delay when the next picture of ours was handed over, whether a hand in it was used or not: also an
empty answer, and one that was thrown away because it was too old. Now each answer that the program is given has one fate, and it is counted (`livewall/studio/ledger.py`):
refused, nobody in it, only hands that were held over a gap, too old, overtaken by a newer one before anything asked for it, on a source that it had
pinned, or used by a step of the scene. Only a used one has a delay, once, and only if the picture that it went into was not dark: from the arrival of the camera's picture to the moment at which the first picture of ours that shows it was
handed to the system. That is still not the moment at which it is seen on a wall.

Two runs of each version in turn (old, new, new, old), 15 s after 4 s of warm-up for each scene, lowest step, OpenGL without a graphics card, photograph with
two hands (`symmetry`: a body), no other program of ours running, 2026-12-26. Each cell: first run; second run. "Used": camera pictures whose hands a step used, after the
warm-up. The new count at commit 2239208, the old one at 853c0ad.

| Scene | New: delay, ms, 50 % / **95 %** / longest | used | pictures/s (95 % of the gaps, ms) | Old count: 50 % / 95 % | pictures/s (95 %) |
|---|---|---|---|---|---|
| field | 91 / **128** / 158; 87 / **120** / 159 | 358; 367 | 25 (50); 26 (47) | 125 / 161; 82 / 115 | 19 (68); 27 (46) |
| waves | 69 / **102** / 121; 72 / **104** / 141 | 426; 418 | 31 (39); 31 (41) | 107 / 144; 70 / 101 | 23 (54); 31 (40) |
| light | 65 / **99** / 134; 65 / **94** / 133 | 427; 427 | 39 (35); 39 (34) | 94 / 128; 65 / 94 | 30 (43); 40 (34) |
| orbits | 66 / **91** / 116; 69 / **100** / 128 | 432; 426 | 34 (37); 32 (39) | 98 / 132; 65 / 91 | 27 (49); 34 (37) |
| shoal | 69 / **102** / 124; 72 / **109** / 133 | 427; 412 | 32 (39); 30 (41) | 86 / 127; 69 / 100 | 27 (48); 32 (39) |
| symmetry | 66 / **101** / 122; 76 / **108** / 120 | 434; 426 | 33 (39); 30 (41) | 81 / 116; 65 / 91 | 28 (44); 33 (39) |
| garden | 91 / **122** / 163; 91 / **121** / 158 | 388; 389 | 30 (42); 29 (41) | 93 / 126; 85 / 116 | 28 (44); 31 (41) |

- **Neither version is quicker.** The first run of the old one fell into slow minutes of this rented computer (the model needed 35 to 54 ms for a
  picture, in the last run 29 to 41). Two hours earlier, at commit bfa7099, one run gave 135 to 185 ms for two hands and 138 ms for the body, with 17 to 29 pictures/s.
- The target of 80 ms is missed in every scene here, before and now.
- The two ways of counting differ where hands come and go: an empty answer or one that is thrown away made a "delay" before, and does not now. With two hands
  that are always there, as here, 93 to 98 % of the answers are used, in `field` 82 %; nearly all others were overtaken by a newer one before a step asked.
  Used of all answers, both runs, warm-up included: `field` 452/552, 460/558; `waves` 532/554, 529/558; `light` 541/553, 540/554; `orbits` 543/562, 541/562;
  `shoal` 539/565, 522/561; `symmetry` 551/571, 539/564; `garden` 491/515, 493/512.
- With `--hands 2` the command also says how large a part of the time every expected hand was there and how many answers a second were used for each. It
  cannot know how many hands are in view, so without the number it writes `null` and why.

### Up to 853c0ad
"Delay" here is the old count: from the arrival of the camera's picture to the next picture of ours, for every answer.

15 s each, lowest step, OpenGL without a graphics card, no other program of ours running. Hands: a photograph with two hands, 0.11 and 0.14 of the
picture's height, neither of them a pinch; "one hand": a photograph with one, 0.10. Body (`symmetry`): a photograph of a whole person, CC BY 2.0.
Eight rounds; in each one every scene ran with the code before #69 and with that of #69, the old code first in one half of the rounds, the new code
in the other. The medians of the eight are given. Somebody was found in every picture of all runs.

| Scene | Found | Pictures/s (95 % of the gaps, ms) | Answers of the model/s | Camera pictures left out/s | Model, ms, 50 % / 95 % | Delay, ms, 50 % / 95 % | The same before #69 | 95 %, now − before, round by round |
|---|---|---|---|---|---|---|---|---|
| field | 2 hands | 20 (63) | 28 | 3 | 44 / 70 | 109 / **150** | 111 / 145 | −2 |
| waves | 2 hands | 26 (50) | 28 | 2 | 38 / 74 | 88 / **125** | 105 / 141 | −15 |
| light | 2 hands | 34 (39) | 27 | 3 | 41 / 78 | 77 / **114** | 104 / 132 | −19 |
| orbits | 2 hands | 27 (47) | 27 | 3 | 41 / 74 | 90 / **125** | 106 / 137 | −12 |
| orbits | 1 hand | 38 (35) | 24 | 6 | 56 / 88 | 89 / **123** | 83 / 118 | +5 |
| shoal | 2 hands | 26 (51) | 28 | 2 | 38 / 69 | 89 / **128** | 106 / 141 | −17 |
| symmetry | 13 of 13 joints | 31 (41) | 29 | 1 | 35 / 62 | 71 / **107** | 66 / 94 | +8 |
| garden | 2 hands | 25 (51) | 23 | 7 | 56 / 90 | 110 / **147** | 105 / 145 | +1 |

- **The speed of this rented computer changes from hour to hour.** The same scene with the same code gave 118 to 196 ms (`field`). An earlier series
  in a quicker hour, just before the last small repairs and always with the old code first, gave 100 to 127 ms for two hands (before: 115 to 136)
  and 26 to 37 pictures/s. Only differences of the same round say something about #69.
- With two hands the answer comes 12 to 19 ms earlier in four of six scenes and as before in the other two. With one hand the search for the second
  one goes on in every second picture: about 5 ms later (in 7 of 8 rounds; the qc's own ten pairs: 9 ms, in all ten), and 24 answers of the
  model a second instead of 27.
- `symmetry` has the same model as before, but every picture is looked at first to see whether it is dark (0.6 ms; making a dark one lighter costs
  4.6 ms). Whether that makes the picture on the wall later is open. Four series, now − before, median: +8 ms (the table), +16 ms (eight rounds, 100
  and 116 ms), −6 ms (nine rounds of 12 s, 90 and 91 ms) and −2 ms (four rounds); the last three with a slightly quicker look that gave the same
  answers and was not kept. All 29 rounds together: +7 ms, later in 19 of them. A second copy of the old code in the third series was 5 ms later
  than the first copy, and the qc's own six pairs gave +3 ms, so this computer does not decide it.
- The model takes more of the four cores than before, so there are 3 to 6 of our own pictures/s less with two hands on this computer, where the same cores draw (7 to
  9 for `light` in the qc's runs). A graphics card would do the drawing; whether that brings them back was not tried.
- Pictures are left out on purpose: the model always takes the newest one, so nothing queues up.
- With a portrait down to the waist `symmetry` finds 6 or 7 joints. Wrists, knees and ankles are not in that photograph: they are reported as
  missing, not guessed.
- An earlier run with other programs on the same 4 cores: 15 pictures/s and 216 ms for `waves`, 11 and 328 ms for `symmetry`. A laptop that is
  busy with something else is slow in the same way.

## Does it see a pinch?
Scenes 4 and 7 need thumb and index finger together. The first version, merged with #67, was never tried on such a hand. On photographs it missed
more than half of them: it took the distance between the two finger tips from the model's own coordinates in metres, and their depth is a guess.
Now the distance is that in the picture, divided by the size of the palm (`hand_numbers` in `livewall/studio/inputs/camera.py`).

Photographs of the Spanish finger alphabet by many people in many rooms ([Zenodo 21351703](https://zenodo.org/records/21351703), CC BY 4.0). The
letter O is a pinch: 111 pictures from 18 films. 15 letters in which the two finger tips are apart: 374 pictures. The films were split into two
halves before the threshold was chosen; both halves are given. Real landmark model, single pictures.

| Rule | Pinches seen | Other hands taken for a pinch |
|---|---|---|
| before: metres of the model, below 0.34 palms | 33 % and 48 % | 4.5 % and 0 % |
| **now: distance in the picture, below 0.30 palms** | **100 % and 93 %** | **0.5 % and 1.3 %** |
| the same, below 0.34 | 100 % and 98 % | 2.3 % and 1.3 % |

- Landmarks of other people, read by others with the same model ([Zenodo 20032888](https://zenodo.org/records/20032888), CC BY 4.0, about 3000 a
  class), below 0.30: "OK" sign 96 %, open hand 0.1 %, pointing 2 %, **fist 32 %**. A fist can count as a pinch; the guide says so.
- Not in the table: five letters in which the thumb lies near the index finger without a pinch (A, F, Q, S, T; 109 pictures). 5 to 44 % of them count
  as one.
- 337 photographs of open hands ([Zenodo 3271625](https://zenodo.org/records/3271625), CC BY 4.0): none counts as a pinch.

**Through the whole program.** Films made of these photographs: an open hand for 1.5 s, a pinching hand of the same or another person that stays
0.6 s, moves 0.4 of the picture's height to the side and stays, then the open hand again. 24 films, 30 pictures/s, the real model, the real scene.
Something was launched or planted, and once only:

| Scene | Before | Now |
|---|---|---|
| orbits: a planet leaves when the fingers open | 7 of 24 | **24 of 24** |
| garden: a tree is planted | 7 of 24 | **21 of 24** |

In the three other films the hand was lost at the cut from one photograph to the next. A line that is lost and not let go plants nothing, on
purpose. Runs of the same films before the last small repairs gave 22 and 23.

These are photographs that are pushed about, not a hand that closes. How a real pinch in front of a webcam looks is not known.

## How far away?
The guide puts the player about 2 m from the webcam. The palm of an adult (wrist to the knuckle of the middle finger, 9 to 10 cm) is then about
0.06 of the height of the picture, that of a child less. The model shrinks what it gets to 192 points on a side before it searches, and the first
version gave it the whole picture. Photographs of hands from the same set, shrunk onto a grey picture of 1280 × 720 with some noise, 48 open and
48 pinching hands for each size; "found": in at least a third of 24 pictures:

| Palm, share of the picture's height | Before: open, pinching | Now: open, pinching |
|---|---|---|
| 0.20 | 45, 46 | 48, 48 |
| 0.14 | 33, 42 | 48, 48 |
| 0.10 | 25, 32 | 48, 48 |
| 0.08 | 18, 26 | 48, 48 |
| 0.065 (1.9 m) | **10, 9** | **48, 48** |
| 0.055 (2.2 m) | 3, 2 | 48, 48 |
| 0.045 (2.7 m) | 0, 0 | 48, 48 |

The metres are for an adult and a webcam as above. Only hands that the model finds when they are large were taken, so 48 of 48 does not mean that
every hand is found. Hands with a palm below 0.035 are left out on purpose: people further back. For an adult that is about 3.4 m, for a child with
a palm three quarters as long 2.6 m.

The independent qc counted again with its own script: other places, a hit only within a palm of the true place, two more shapes of the open hand,
and photographs of real rooms behind it. Of 48, open and pinching:

| Palm | Before: on grey; in rooms | Now: on grey; in rooms |
|---|---|---|
| 0.10 | 22, 24; 8, 22 | 47, 48; 48, 48 |
| 0.065 | 1, 4; 2, 4 | 46, 48; 44, 48 |
| 0.045 | 0, 0; 1, 0 | 44, 48; 40, 46 |

What was changed (`livewall/studio/inputs/closer.py`): each known hand has a model of its own, which gets a square around the place where the hand
should be now. While a hand is missing, parts of the picture are searched in turn, large and small ones.

Two hands at once, still or moving up and down with up to 2 heights/s, 40 pairs, share of the pictures with both after a third of a second:

| Palm | Before | Now |
|---|---|---|
| 0.14 | 60 to 88 % | 89 to 90 % |
| 0.10 | 18 to 48 % | 85 to 90 % |
| 0.065 | 0 to 11 % | 93 to 100 % |

- The price: a hand is told only when it was found twice, so it comes one picture later than before. A second small hand waits for the search to
  come by: at 12 places, 30 looks/s, half of the time told by picture 9 to 11 (0.3 s), 9 of 10 by picture 15 to 19, the last one in picture 23
  (0.8 s). A computer that looks less often needs longer.
- Two hands that pass each other, one in front of the other (12 pairs of photographs a size): once they are 3 palms apart, both are told again
  after at most 8 pictures (palm 0.14) and 12 pictures (0.10). Before: in 4 of 12 pairs at either size one of the two was still missing 1.2 s
  later, some of them because it had never been found.
- One photograph in which a pinching hand fills the whole picture: no hand, before and now.
- A look at small parts sees more hands where there are none. In 164 photographs without a hand, 30 pictures each (Zenodo 3271625; a 165th, filed
  there as "without", has folded hands in it and they were found): one blurred orange thing was taken for a hand most of the time. Before: none.
- With two hands known, somebody who comes much nearer waits up to 3 s for their turn.

## In a dim room?
A class with a projector is dim. The same photographs of hands that the model finds when they are large, one in each picture and always at the same
place, made darker or blurred to the side. Found in at least 8 of 24 pictures, 48 open and 48 pinching hands:

| Picture | Palm | Before: open, pinching | Now: open, pinching |
|---|---|---|---|
| a quarter of the light, noise of 8 grey levels | 0.10 | 0, 0 | **46, 46** |
| | 0.065 | 2, 0 | **42, 37** |
| an eighth of the light, the same noise | 0.10 | 0, 0 | 15, 21 |
| | 0.065 | 0, 0 | 3, 7 |
| blurred by half a palm | 0.10 | 3, 1 | 19, 3 |
| | 0.065 | 5, 1 | 17, 4 |
| blurred by a whole palm | both | 1 of 192 | 0 of 192 |
| a quarter of the light and blurred by half a palm | both | 0 of 192 | 6 of 192 |

The shape of the hand counts in the dark: the qc's script (above), with two more shapes, found 35, 45 at 0.10 and 30, 40 at 0.065 at a quarter of
the light on grey, 34, 40 and 29, 33 in rooms.

Two hands in one picture at a quarter of the light are harder: both were found in 14 and 17 of 24 pairs (palm 0.14 and 0.10), in half of the
pictures. In a light picture: in all 24, in 79 and 86 % of the pictures.

The body model found no joint in the photograph of a whole body at a quarter of the light, and finds all 13 now, also at an eighth.

- What was changed: a picture of which all but the brightest 0.5 % is below 140 of 255 is made a little softer and lighter before the model gets it
  (`_brighter` in `livewall/studio/inputs/camera.py`). Lighter alone made it worse, softer alone helped less. With a lamp or a window in the
  same part of the picture nothing is changed.
- Blur stays a limit. A camera that needs 1/30 s for a picture blurs a hand by half a palm at about 1.5 m/s. More light on the player helps
  twice: less noise and shorter pictures. How a real webcam behaves in the dark is not known; many reduce the noise themselves.

## A source that falls silent
```
python tools/studio_report.py silence
```
From the last answer to the first picture without that hand, real time, in the middle of a pinch, six scenes (the body of `symmetry` has its own
test), no other program of ours running. Two limits in the program, whichever is reached first: 210 ms after the answer, and 250 ms after the camera's picture that
the answer is about. Up to 853c0ad there was only the first, so an answer that came late about an old picture could hold a hand for longer than
250 ms after the picture; now an answer about a picture older than that is not used at all.

| Commit 2239208, two runs | answers 50 ms after their picture | answers 150 ms after their picture |
|---|---|---|
| 60 pictures/s | 217 ms | 117 ms |
| as fast as the processor draws 960 × 540 | 220 to 252 ms | 118 to 162 ms |

853c0ad in the same half hour: 235 to 236 ms at 60 pictures/s and 224 to 289 ms as fast as the processor draws; 228 to 244 and 240 to 407 ms while other
programs kept the 4 cores more than busy.

**The price.** A model that needs more than about 110 ms for a picture can no longer hold a hand all the time, because the next answer comes too late. A hand
that is lost and found again has a new name: it does not go on with a pinch that it had before. Written clocks, a hand that is always there, a camera with 30
pictures/s, 60 s each with 24 different beginnings, 60 and 25 of our pictures/s, the classes `Hub` and `Camera.slow` of this program; up to 853c0ad none of
these hands was lost. Each cell: mean, and from the least to the most of the 48 runs:

| The model needs | the hand is there, % of the time | lost in 10 s | the panel says "too slow for hands", % of the time |
|---|---|---|---|
| always 105 ms or less; 90 ms, varying by up to 20 % | 100 | 0 | 0 |
| 100 ms, varying by up to 20 % | 100 (99 to 100) | 1 (0 to 5) | 15 (6 to 29) |
| always 110 ms | 100 (98 to 100) | 1 (0 to 9) | 100 (99 to 100): it warns at the very limit |
| 110 ms, varying by up to 20 % | 97 (94 to 99) | 12 (4 to 26) | 98 (93 to 100) |
| always 120 ms | 94 (80 to 100) | 26 (0 to 66) | 100 |
| 130 ms, varying by up to 20 % | 78 (72 to 84) | 53 (39 to 68) | 100 |

**One thing goes back on purpose.** On a page of the explanation a hand that has gone leaves its place behind for 0.6 s (`_where_it_rested` in
`livewall/studio/engine.py`): what it carried goes back to where the hand last rested, for instance the point to be moved on page 3 of `field`. That is no use of
an old picture of the camera as a new one, and it is the same as before round 6; no other thing in the program moves for a hand that is gone.

**A source that changed during an explanation ended the program.** With a hand of the camera on a page of the explanation, O (open the camera again),
also after a while with the mouse, stopped the Studio with an error, on 853c0ad too: that page asked the new source for something before it had said anything.
Repaired and tested with O and U.

The force and the ring of the hand are gone then. In `field` and `waves` its light fades for another half second; it moves nothing.

With Penumbra (real engine, sender killed): hands gone after 200 to 217 ms, wall black after 400 to 417 ms (`integrations/penumbra/studio/README.md`).

## Pinches that make something, and those that must not
```
python tools/studio_report.py commits --times 60
```
A pinch and a letting go plant a tree in `garden` and launch a planet in `orbits`. Written attempts, 60 of each kind and scene: the numbers that a detector
gives (30 a second, uneven, trembling, 40 to 90 ms late), through the real tracker, hub and scene, on a clock of their own (accelerated). No hand of a
person, no camera. "By mistake": a tree or a planet that nobody let go of. "Called off": a pinch that the scene had been told of ended because its hand was out of
sight or in doubt; the hand may try again. Before: the hands of 853c0ad, after: those of #73. Of 60:

| Attempt | `orbits`: made | by mistake | `garden`: made | by mistake | called off, both scenes |
|---|---|---|---|---|---|
| open, pinched, moved, open: always seen | 60 → 60 | 0 | 60 → 60 | 0 | 0 |
| the same, the hand is missing in 5 % of the pictures | 60 → **26** | 0 | 26 → **26** | 0 | 0 → 34 |
| the same, missing in 15 % | 60 → **4** | 0 | 5 → **4** | 0 | 0 → 54 |
| gone at the end of the pinch, back open | | **6** → 0 | | 0 | 49 → 55 |
| gone for good while pinched | | 0 | | 0 | 56 → 56 |
| it comes in pinched, and opens | | **60** → 0 | | **60** → 0 | 0 |
| never quite closed | | 0 | | 0 | 0 |
| two hands, one pinched, meet quickly (2 heights of the wall a second) and part again | | **20** → 0 | | **20** → 0 | 60 → 60 |
| the pinched hand goes, and in the same picture an open one is found 0.08 to 0.45 heights of the wall away | | **31** → 1 | | **31** → 1 | 29 → 59 |

With fewer pictures a second (`--fps 15`, `--fps 10`) the hand has more time to be elsewhere, and the last row does not get to zero: 58 → 9 of 60 at 15, 53 → 20 at
10 (the row before it 53 → 0 and 55 → 0, always seen 60 of 60 at both). **A limit: with a slow camera and a second person's open hand close by, a pinched hand that is
lost can still be taken for that one**, and one that is found nearer than 0.08 heights of the wall always is. One player at a time in `orbits` and `garden` does not
meet it as long as no hand moves faster than about 3 heights of the wall a second, and at 25 pictures a second or more it is seldom. At 10 a second one gap of
60 falls between two pictures ("gone at the end": 1 before, 1 after): in no picture was the hand missing.

What is counted as made in the second and third row had a gap in the middle of the pinch before, and nobody could know what the hand did there. Now a
pinch that was not seen from its beginning to its end is broken off. That is the first price: **a detector that loses the hand often lets few pinches
through.** Nobody has to guess what happened, and G, F and X do the same with a key.

The second price: while the other hand is near, a pinch is broken off although both hands are seen. 1500 written pinches at each rate with an open hand at rest
somewhere (a script of the review, not in the repository). Not made, by how near the two came, in heights of the wall:

| Pictures a second | nearer than 0.05 | 0.05 to 0.10 | 0.10 to 0.15 | 0.15 to 0.20 | further |
|---|---|---|---|---|---|
| 30 | 179 of 179 | 66 of 233 | 0 of 263 | 0 of 278 | 0 of 547 |
| 15 | 164 of 165 | 187 of 222 | 19 of 276 | 0 of 264 | 0 of 573 |
| 10 | 155 of 157 | 218 of 218 | 214 of 271 | 23 of 309 | 0 of 545 |

So: keep the other hand down, or a fifth of the wall's height away.

The third price: a pinched hand that is moved fast is taken for another one, although it is alone and always seen. 150 written pinches in each cell, one move
from rest to rest (another script of the review). Not made, by the greatest speed of the move in heights of the wall a second; before, every cell was 0:

| Pictures a second | up to 2 | 2.5 | 3 | 4 |
|---|---|---|---|---|
| 30 | 0 | 0 | 0 | 140 |
| 25 | 0 | 0 | 17 | 150 |
| 15 | 0 | 3 | 70 | 146 |
| 10 | 0 | 19 | 111 | 137 |

If the detector also mixes up left and right all the time, it begins at 2 (15 of 150 at 30 pictures a second). That is the fastest moment of a move, almost
twice its mean speed. So: pull slowly, and take a second for the height of the wall. A move over the whole height in 0.7 s or longer was made every time at every
one of these rates; in 0.55 s 141 of 150 were not at 10 pictures a second, 51 at 15 and 1 at 25. "60 of 60" in the first table holds for slow moves.

The fourth price, found by the independent check of #73: a place that trembles a lot looks like a fast move. 150 slow, clear, written pinches in each cell, at 30
pictures a second; before, every cell was 0. The trembling is the standard deviation of the hand's place from picture to picture, in heights of the wall:

| Trembling | 0.010 | 0.0125 | 0.015 | 0.0175 | 0.020 |
|---|---|---|---|---|---|
| Not made, of 150 | 0 | 7 | 38 | 91 | 132 |

At 15 pictures a second it is almost none. How much does the real model tremble? On the 48 films of photographs described below, with written camera noise and a
hand that stands still: 0.0007 of the wall's height for the open hand and 0.0019 for the pinched one in the median film, with the middle-sized reach (the wall is 0.6
of the camera picture's height). In the half second after the fingers had closed it was more than 0.0125 in 4 of the 48 films; when the hand stood still again after
its move, in none. The smallest reach (0.2) makes everything three times larger: 12 and none. A real camera, a real arm and a dark room are not in these numbers: the check on the real laptop counts the pinches that were called off.

After a pause (or another change) only pictures from after the key count, and a pinch that was closed before it does nothing. One that closes just before the key can
still be taken for a new one, because the tracker needs two pictures to call it a pinch. Launched in `orbits`, at 10, 15 and 30 pictures a second, answered 70, 60 and 30 ms later: closed in the last
0.05 s before the key 34, 27 and 40 of 44; 0.05 to 0.1 s before it 8, 1 and 1 of 40; earlier 0 of 36.

A hand that is only in doubt goes on pulling, pushing and choosing by resting: what it does by being somewhere is the same whichever of the two it is. Only its pinch
and its ink end. A hand that is missing pulls and pushes nothing in the Studio's own pictures. In the optional Penumbra it pulls nothing, but until it is given up
(0.12 s) it still slows the lights beside it, pushes them out of its middle, sends its first ripple, and with two hands lights still stream between them (read in its
shaders, not measured).

How often does the detector lose a pinching hand? Films made of licensed photographs of hands (an open hand, a pinching one, an open one, each still),
through the real model: 48 pairs, 33 of them made a planet or a tree after the change (before: 48 in `orbits`, 32 in `garden`), none was made before the hand
opened. In 12 of the 15 that made nothing the model had lost the hand in exactly the picture in which one photograph takes the place of the other,
which no real hand does. (Counted once, before the last changes to the limits above, with a script that is not in the repository, as the photographs are not.) So this
number is neither good nor bad news about a real hand. It has to be counted in front of the wall: 20 pinches, at least 18
of them made (`docs/STUDIO.md`, section 5, says what a player can do).

## The dark wall and the way out, while a question is made
```
python tools/studio_report.py keys --renderer gl --times 6
python tools/studio_report.py keys --renderer cpu --times 4
```
E begins the making of a question: up to 853c0ad that was one piece of work inside one picture, and a B or Q pressed meanwhile waited for the end of it.
Now a question is made in pieces: a picture gives it 25 ms and the end of the piece that was begun, the picture with the key E twice that. Of all keys since the last
picture Q counts first, then B. Real time, the whole program with the window of the laptop on the virtual screen and **no window for the wall**, nothing else running,
lowest step, seed 1. The key is put where the window's own keys are taken from, by another
thread at a time that was set: at the same moment as E, or up to 0.6 s after it. "B": until the first dark picture has been handed over, and that picture
is read back: every pixel of it is black. "Q": until all windows are closed. Median / longest, in ms, before → after. Before: the same measurement on
bfa7099, whose keys are those of 853c0ad. After: #72, at an earlier state of that work with the same code for the making of questions.

| OpenGL, 6 times | B with E | B after E | Q after E | E → the question is there |
|---|---|---|---|---|
| field | 18 / 23 → 16 / 18 | 50 / 91 → 58 / 63 | 28 / 76 → 40 / 55 | 86 / 597 → 83 / 621 |
| waves | 407 / 434 → 16 / 23 | 120 / 375 → 56 / 66 | 139 / 446 → 44 / 60 | 436 / 604 → 599 / 724 |
| light | 21 / 32 → 16 / 23 | 42 / 52 → 29 / 42 | 24 / 47 → 15 / 38 | 80 / 608 → 70 / 591 |
| orbits | 19 / 21 → 16 / 21 | 26 / 49 → 26 / 47 | 31 / 44 → 36 / 42 | 66 / 590 → 77 / 599 |
| shoal | 265 / 288 → 16 / 30 | 65 / 213 → 56 / 77 | 62 / 271 → 40 / 77 | 297 / 590 → 419 / 636 |
| symmetry | 21 / 28 → 16 / 19 | 49 / 57 → 47 / 53 | 31 / 50 → 22 / 33 | 75 / 595 → 77 / 610 |
| garden | 125 / 138 → 17 / 18 | 68 / 178 → 42 / 64 | 80 / 129 → 38 / 71 | 178 / 636 → 178 / 614 |

| Processor, 4 times, longest only | B with E | B after E | Q after E |
|---|---|---|---|
| field | 27 → 16 | 164 → 129 | 156 → 167 |
| waves | 400 → 16 | 434 → 56 | 364 → 39 |
| light | 21 → 16 | 92 → 78 | 59 → 70 |
| orbits | 19 → 17 | 92 → 73 | 95 → 72 |
| shoal | 330 → 18 | 335 → 88 | 362 → 88 |
| symmetry | 23 → 18 | 92 → 93 | 86 → 89 |
| garden | 122 → 17 | 189 → 108 | 161 → 189 |

What is left is the picture that was being drawn when the key came, and the dark one. With the processor alone one picture takes 60 to 100 ms here, so two of
them are up to about 190 ms. The price: the question of `waves` and `shoal` comes about 0.1 to 0.2 s later than before, because the pictures go on meanwhile.
"E → the question is there" is an upper limit: in half of the times it was looked for only after the dark picture of a B that came up to 0.55 s after E, hence the
longest values near 600 ms in every scene. B held down keeps the wall dark: repeats of the key count as the same press, also when a picture takes longer than the
time between two of them (tried with the real OpenCV window and the repeats of the X server, a picture every 0.25 s). A keyboard that repeats less
than about 4 times a second would open it again. GLFW, the window with OpenGL, hands out no
repeats. A wall that is dark opens with a short press; held down longer it goes dark again.

Not in it: the way from a real key through Windows to the program, and from the hand-over to the light on the wall. A projector's own picture delay comes on
top. No program can make a wall dark that hangs in a driver: the button Blank or AV mute of the projector stays the last resort (`docs/STUDIO.md`, section 5).

## Every scene 20 times
```
python tools/studio_report.py cycles --times 20
```
Accelerated. Begun, played through question and explanation, left; every third time left in the middle of a hand. Drawn by the processor, 480 × 270.

| Scene | MB after 4 | MB after 20 | Most |
|---|---|---|---|
| field | 80.6 | 80.8 | 81.8 |
| waves | 92.6 | 92.7 | 92.7 |
| light | 88.8 | 88.8 | 88.8 |
| orbits | 89.3 | 89.3 | 89.3 |
| shoal | 91.0 | 91.0 | 91.0 |
| symmetry | 91.5 | 91.5 | 91.5 |
| garden | 94.2 | 94.2 | 94.2 |

## 30 minutes of the whole program
```
python tools/studio_report.py soak --minutes 30 --renderer cpu
```
Real time, real windows, written traces of all seven scenes one after the other, and an operator who presses a key by chance every 2 to 9 seconds
(black, pause, reset, scene, pin, wall, mouse, help, brightness, calm). Other programs were running on the same 4 cores.

| | |
|---|---|
| Pictures | 22,197; median 12.3 per second, median of the 95 % gap 156 ms, longest gap 1.5 s |
| Memory | 233.8 MB after 5 minutes, most 239.7 MB, 233.5 MB at the end |
| Trend | −0.6 MB per hour over minutes 5 to 30. It goes up and down with the scenes, between 221 and 240 MB, so the slope of a part means nothing |
| Threads of Python, handles | 1 and 7, from minute 5 to the end |
| Faults | none; 323 keys pressed by chance |

An earlier run, before the last repairs of the scenes: 28,359 pictures, no fault. Its memory went up and down between 298 and 318 MB after 5 minutes
and came back to 299 again and again; 286.6 MB at the end.

The same with OpenGL (`--renderer gl`), again with other programs on the same cores and at low priority:

| | |
|---|---|
| Pictures | 48,262; median 27.4 per second, median of the 95 % gap 51 ms, longest gap 1295 ms |
| Memory | 284.8 MB after 5 minutes, 285.0 MB at the end and at most; trend 0 MB per hour |
| Textures, buffers, programs | 114, 4, 17: the same in every line of the log from minute 5 to the end |
| Threads of Python, handles | 1 and 8, from minute 5 to the end |
| Faults | none; 325 keys pressed by chance |

OpenGL without a graphics card says nothing about the memory of a real one. OpenCV and the driver have threads of their own, which are not counted.

## What a scene asks, and where the right answer stands
The look that the order asks for: `scenes.make(key, seed=seed).ask()` for seeds 1 to 12. Meaning and place are counted apart: the words of the right
answer, and which of the three choices it is.

| Scene | 853c0ad: right answers | their places | Round 6: right answers | their places |
|---|---|---|---|---|
| light | "Vàng" 12 | 3 3 3 3 3 3 3 3 3 3 3 3 | "Hồng tím" 12 | 1 2 1 1 2 3 3 1 3 1 2 3 |
| field | "Vẫn đứng yên" 12 | always 2 | stays 6, to the right 3, to the left 3 | 2 3 2 1 2 3 2 1 2 3 2 1 |
| waves | "Tùy chỗ gặp" 12 | always 2 | higher 4, nearly flat 4, deeper 4 | 1 2 3 1 2 3 1 2 3 1 2 3 |
| garden | "Cong về phía nắng" 12 | 1 2 3 1 2 3 1 2 3 1 2 3 | left 4, right 4, nearly straight 4 | 1 3 2 3 1 2 1 3 2 3 1 2 |
| orbits, symmetry | one each | always 2 | not changed | always 2 |
| shoal | "Có, cả đàn cùng đổi" 12 | always 1 | not changed | always 1 |

Then what a class does: seeds 1 to 12, 8 s of the scene's own trace, a question, its explanation, 1 s, a question again, three questions in all.

| Scene | 853c0ad: the next question had the same right place / the same right words | Round 6 |
|---|---|---|
| light, field, waves, garden | 24 of 24 / 24 of 24 | 0 of 24 / 0 of 24 |
| orbits, symmetry | 24 of 24 / 24 of 24 | the same, on trial |
| shoal | 23 of 24 / 23 of 24 | the same, on trial |

- These are twelve seeds, not twelve starts: the Studio starts with seed 1 if no other is given, so every start, and every R, begins with the same
  question. A class that comes back tomorrow sees question 1 again, then the others in the same order.
- Can a class be right by habit? The independent check asked 210 questions in each of the four scenes, seven in a row with 30 other seeds. The same words as last
  time were never right. The same place as last time: `light` 13 %, the others never. Always one place: `light` 34 %, `field` 50 %, `waves` 33 %, `garden` 40 % (a
  third is chance; that is with places that change from question to question: `garden` has 49 % if nobody touches the wall and 54 % with the scene's own trace, because
  then two places mostly take turns). **The cases take turns, and that can be learned**: in `waves` the place after the last one was right every time, in `field` the middle every other time.
- **The words of the question name the case, so nobody needs the picture**: a rule that only matches words ("lệch về phía bên phải" with "Về nguồn bên phải")
  was right in every question of `field`, `waves` and `garden`, and in 93 % of `light` (there: take
  the choice that is not brown, white, dark or "vẫn …"). A right choice alone does not show that somebody has understood. That is what the page "Vì sao?" is for.
- With the keys too: V, N, F or A pressed by the class before every question, three rounds, three seeds: never the same question twice in a row. (V in
  `waves` did bring crest and trough twice in the first version of this.)
- No law was bent for this. In `field` the marked point stands in the middle, or off it to one side; in `waves` the two waves are both crests, crest and
  trough, or both troughs at the point and the moment that are marked; in `garden` the sun goes to the other side or above; `light` goes on to other lamps
  and to a lamp that goes out. The first question of `light` is the same in every run: it begins a lesson.
- `orbits`, `shoal` and `symmetry` keep their one question. Whoever has seen it once knows the place. They are marked "thử nghiệm" on the panel.
- What the program changed for a question stands under it, and is compared from outside: the hands or lamps before the key, and those of the question. 400
  arrangements of the lamps, 60 of the sources in `field`, 24 in `waves`: the label named each one that was put, moved, switched or made as strong as the
  other, and no other. The first version left some moves of the lamps and all hands that had gone some seconds before unsaid.
- `tests/test_studio_lessons.py` holds all this, with the frozen picture of a question and that of its explanation.
- Every step of two rounds in `light`, `field`, `waves` and `garden`, and of one round in the others, was drawn at 1280 × 720 in the highest and in the
  lowest step and looked at by the program's author, a program itself: accents whole, no words on each other, no answer before the class has chosen, marks
  with a shape beside every colour. **No person has looked, no class, and nobody from the last row of a room.**
- Whether anybody learns more from it was not tested and is not said.

## The same installation every time
```
python3.11 tools/check_setup.py "<a new folder>/LiveWall lớp học/bản thử"          # about 700 MB, needs the network
```
On 853c0ad `Studio.cmd` started whatever stood in `.venv-studio` as soon as `ready.txt` and `python.exe` were there: also with a file missing, with the packages of
another version, or after the list of packages had changed. (A setup that was stopped was already noticed then.) Now both `Studio.cmd` and the setup look first whether the note is that of this version, of this lock
file and of this Python (3.11, 64 bit), and whether every file that the packages have brought, program or data, is still there and has its length. Two bytes exchanged in a file of the same length are only
found when the setup itself runs, and a list of a package's files that was cut off exactly at the end of a line is not found at all. The look at every start takes 0.2 s here and no
network. What is whole is left alone; what is not is repaired from the lock file, whose checksums `pip` compares.

The command copies the project into a folder with spaces and accents and breaks it there. On this computer (Linux, Python 3.11.18): 24 of 24 steps. A first setup
(19 s), a second start without a network, an old note, another list of packages, a program and a data file that are gone with and without a network, a setup that was stopped, models that
are missing, that are fetched once and never again, one changed bit in a model, a window with a trace, a camera that is not there, and the packing for a computer
without a network. "Without a network" is here: `pip` and the fetching of the models are sent to an address where nobody listens; the computer itself still had one. **On Windows it runs in `.github/workflows/studio-windows.yml`, on a computer without a webcam, a projector or a graphics card, with nobody in front of it.** There
(Windows Server 2025, build 26100, not the Windows 10 or 11 of a laptop; Python 3.11.9) 25 of 25 steps passed the first time, with `Studio.cmd` started as by a double click: the installation took 28 s, the check 0.3 s. Nine of the 22 files of the Studio's own tests run there after
it (the setup, the core, times, keys, hands, the camera's part, this report and its note, and since #79 the windows, one of them a real one that fills that computer's screen); the first time one of them failed, because it took the packages for files of the project where `.venv-studio` lies in the project's folder, on Linux too. The test was wrong, not the program. That all this
passes says that the installation works, and nothing about a classroom: the window that was opened there was drawn by a processor, 15 pictures a second.

## What stands behind a number
Every run of `tools/studio_report.py` writes a new file with a note (`livewall/studio/record.py`): the commit, what was changed since, which files of the program are not in it, one checksum of all files that
the Studio uses (the same from Git and from a ZIP file), the command, the system, processor, memory, power supply, the graphics card that really drew, the screens
with their size, rate and scaling, the camera with what was asked of it and what it gives, the versions of the packages, the checksums of the models, the steps of
quality with their times, how long it warmed up, and how long it really ran. What the system does not say is null, with the reason. A run that was ended early, by
Ctrl+C or by an error, writes its file too, with `complete: false` and what it had measured until then. Whether the folder takes a file is tried before the first picture; the commit and the checksum are those of the
moment at which the program began, and if a file of it is another one at the end, that is said and there is no PASS. In what a driver says when it fails, a path is told without its folders, the home folder and the project's in every way of writing them, others as far as their form can be known; what follows a Windows folder without a file name goes too, up to the next colon or quote. `--doctor` shows the first twelve characters of the same checksum. No name of the computer, no folder, no serial number.

`pilot` is the measurement for the real laptop: three trials of 120 s of `light`, `field` and `waves`, each after 10 s of warming up, on the wall, judged at the end
with PASS, FAIL or INCONCLUSIVE, for the profile that it names (mouse, or so many hands; `--hands` without a camera is refused). The numbers are compared before
they are rounded. The limits with a number in the order (30 pictures a second, 40 ms, with hands 80 ms, 90 % of the pictures, 10 answers a second and hand, 250 ms) stand in the file apart
from ours, which say what the order means by "sustain", "no hangs" and "real moving hands":

| Ours | What the order's numbers alone called good |
|---|---|
| at least 30 pictures a second in the slowest 10 s | 100 s at 60, then 20 s at 15 |
| at least 20 in the slowest 2 s | one time of 6 s at 10 |
| at most 5 % of the time in pictures that stood for more than 60 ms | 6 s at 10 a second in every 29 s, or 0.8 s in every 4 s |
| at most 1 % of the time in pictures that stood for more than 100 ms, and none for more than 500 ms | 0.9 s of standing after every 1.1 s; 3.5 pictures a second for 54 of 120 s |
| all hands for 90 % of the time, not only of the pictures | nobody in front of the camera for those 54 s |
| so many hands as were promised have moved in the last 5 s (0.03 of the wall's height or more, after smoothing over 0.15 s, so that trembling up to about 0.02 does not count, nor does small and quick waving: two waves a second count from a width of about 0.14 on always, up to about 0.06 never, between them it depends on the moment; a hand that has just come has not moved yet) for 75 % of the time that all are seen; else INCONCLUSIVE, for it is not the computer that failed | a hand that lies there, or a thing that is taken for one, also when the camera loses it now and then |

What still passes: short slow pieces that together take less than 5 % of the time, and pictures of 40 to 60 ms as long as they are not more than one in twenty (this is the order's p95), alone, in one piece or in pieces that come back: 7 s in a row at a little over 20 a second, twice in a trial; 1 s at 17 in every 7 s. A computer that is only
just quick enough fails by one hang of half a second, through the slowest 10 s. A screen with 24 or 30 pictures a second (they are 29.97) cannot pass: set it to 60. How
fast the pictures come in the 10 s of warming up is written down and not judged; a key, and a camera that stops, count there too. The longest time without all hands is told beside the trial. PASS needs all nine trials whole, with nothing missing. It is never PASS if a key or
a button was used, if the picture was dark or paused, if the scene, the input or the screen of the wall changed, without `--display`, if the wall's window leaves more than 2 % of its screen free, or with a still picture instead of
a webcam: all of that is fast on every computer. A camera that stops is a FAIL, also if another one was opened after it. The goal of the highest step (60 pictures per
second at 1280 × 720, all the time in that step) is written beside each trial, and is no part of the verdict.
Here it ran in trials of 20 s for #79 (above, "With a window that fills the wall's screen") and whole for the candidate (below): this computer has no graphics card and no projector, so neither says anything about the laptop's.

`profile` says where the time of a picture goes, stage by stage: keys, simulation, the picture as data, the panel, drawing,
handing over, and with a camera the detector and the way of a camera's picture. Its table for this computer stands with the candidate, below.

## The candidate of round 6
Measured at 3ea8f77b, the merge of #79 (its code: `8b48b290307e` in `--doctor`), tree unchanged, nothing else running, on the virtual computer of the first section. Evidence for the software only. "Old" is 853c0ad,
where the round began (for the keys: 2c7e724, #71, see there), in turn with the new one in the same hour; the numbers further up are of other hours and other code and are not to be put beside these.

**Without a window for the wall.** `pace --renderer gl` and `pace --renderer cpu`, lowest step, 15 s each after 2 s of warming up, two runs: pictures per second; 95 % of the gaps, ms. Every picture counts in both columns, also
those at a change of page. `camera --picture`, OpenGL: a still photograph of a
woman who shows both hands (STILL, nothing moves). `cycles --times 20`.

| Scene | OpenGL, old → **new** | Processor alone, old → **new** | Camera picture → ours, 95 %, ms (pictures/s) | MB after 4 and after 20 times |
|---|---|---|---|---|
| light | 52, 48; 25, 27 → **53, 45; 25, 30** | 19, 17; 84, 89 → **51, 46; 28, 32** | 114 (33) | 167.6 → 167.6 |
| field | 40, 35; 32, 36 → **39, 33; 31, 39** | 16, 14; 79, 93 → **46, 39; 28, 34** | 154 (20) | 153.8 → 155.4 |
| waves | 45, 39; 28, 33 → **45, 37; 28, 34** | 17, 14; 86, 106 → **37, 33; 36, 40.4** | 136 (26) | 167.7 → 168.0 |
| orbits | 48, 42; 27, 29 → **46, 42; 28, 30** | 21, 19; 73, 81 → **47, 43; 31, 33** | 116 (29) | 168.0 → 168.0 |
| shoal | 38, 35; 35, 39 → **39, 35; 36, 39** | 16, 15; 91, 96 → **29, 25; 56, 63** | 117 (26) | 169.5 → 169.5 |
| symmetry | 40, 36; 31, 36 → **39, 36; 33, 35** | 21, 17; 74, 92 → **42, 37; 33, 42** | 114 (29) | 169.8 → 169.8 |
| garden | 31, 28; 46, 54 → **31, 27; 47, 58** | 19, 17; 142, 147 → **38, 33; 41, 47** | 130 (27) | 169.9 → 169.9 |

Both runs keep 30 pictures/s and 40 ms: with OpenGL all but `garden`; with the processor alone `light`, `field` and `orbits`, old none. `waves` (40.4 ms) and `symmetry` (42) miss the 40 ms in one of two, `shoal` and `garden` in both.
With OpenGL nothing changed beyond what two runs of the same code differ by. In the highest step with OpenGL: 10 to 24 pictures/s, old 11 to 25: the goal of 60 is missed. 80 ms from the camera's picture are missed in every scene.
A visible answer in picture 1 in all seven scenes, three seeds each. The self-test passes 7 of 7. A hand of a silent source is gone after 217 ms at 60 pictures/s with nothing drawn; where the processor draws as fast as it can after 127 to 267 ms:
over 250 ms in 2 of 12, because a picture takes that long here.

The camera **with** a wall of 1920 × 1080, OpenGL, the same still photograph, one run each, measured by the independent qc session on the same program (`8b48b290307e`), 95 %, without → with:
`light` 127 → 143 ms (30 → 21 pictures/s), `field` 157 → 171 (19 → 15), `waves` 137 → 150 (24 → 18). So with hands and a wall no lesson keeps 30 pictures/s on this computer.

The Studio's own tests with the Studio's interpreter on a virtual screen (`tests/test_studio_*.py`, `test_documented_commands.py`, `test_dotcheck.py`), run by the same session: 1194 passed, 1 skipped.

Where the time of a picture goes (`profile`, OpenGL on the processor, no wall, median in ms; keys, panel and the rest are 1.1 ms or less together):

| Scene, highest → lowest step | Simulation | Picture as data | Drawing | Handing over | One turn of the program |
|---|---|---|---|---|---|
| light | 1.1 → 0.6 | 1.3 → 1.2 | 29.6 → 10.3 | 4.9 → 4.8 | 38.8 → 18.5 |
| field | 0.7 → 0.2 | 3.1 → 2.2 | 66.2 → 14.9 | 6.3 → 5.0 | 79.5 → 24.6 |
| waves | 5.6 → 1.9 | 1.2 → 1.0 | 42.4 → 12.6 | 5.1 → 5.0 | 55.5 → 21.6 |
| orbits | 0.4 → 0.2 | 2.0 → 1.7 | 43.1 → 11.7 | 5.0 → 4.8 | 53.2 → 20.0 |
| shoal | 4.5 → 2.1 | 2.0 → 2.0 | 44.0 → 12.8 | 5.1 → 5.1 | 59.8 → 24.1 |
| symmetry | 0.5 → 0.2 | 2.3 → 2.1 | 49.9 → 14.6 | 5.0 → 5.0 | 60.7 → 23.7 |
| garden | 1.8 → 0.8 | 1.6 → 1.4 | 62.8 → 17.2 | 5.5 → 5.0 | 75.9 → 28.5 |

Drawing is what a graphics card would do. Without one it is the most of every picture, in both steps.

**The pilot with a window that fills a wall of 1920 × 1080**, on the desktop of "With a window that fills the wall's screen" above; the wall's window was looked at from outside and by the tool in every trial. Three
trials of 120 s a scene, each with new windows, counting from 10 s on. Pictures per second; 95 % of the gaps, ms; pictures per second in the slowest 10 s; what the tool says of the trial:
```
python tools/studio_report.py pilot --renderer gl --display 1
python tools/studio_report.py pilot --renderer cpu --display 1
```
| Scene | OpenGL on the processor (llvmpipe) | Processor alone |
|---|---|---|
| light | 32.0; 39.9; 26.4 FAIL<br>32.8; 38.2; 29.3 FAIL<br>30.8; 40.8; 28.1 FAIL | 37.4; 37.8; 33.0 **PASS**<br>39.2; 34.8; 34.8 **PASS**<br>40.1; 34.3; 34.9 **PASS** |
| field | 25.7; 47.8; 23.6 FAIL<br>26.4; 46.2; 24.3 FAIL<br>26.6; 46.2; 24.4 FAIL | 32.2; 41.9; 26.7 FAIL<br>32.9; 40.3; 28.4 FAIL<br>35.8; 36.7; 31.3 **PASS** |
| waves | 27.2; 44.9; 25.1 FAIL<br>26.5; 46.4; 24.9 FAIL<br>26.5; 46.0; 25.1 FAIL | 28.5; 45.0; 25.8 FAIL<br>27.2; 47.4; 25.2 FAIL<br>27.1; 47.4; 24.6 FAIL |

**Both pilots FAIL here, as in #79.** Processor alone: 4 of 9 trials pass (`light` in all three). OpenGL: 0 of 9; by the averages alone 2 of 9 keep 30 and 40, but not in their slowest 10 s, which the tool asks for because the order
says "sustain". The other limits (slowest 2 s, share of slow and of standing pictures, longest gap) passed in all 18. The goal of 60 in the highest step was reached in none.
With the processor alone every trial ran in the lowest step throughout. With OpenGL the program begins in the highest one, as in a lesson: `field` and `waves` were in the lowest after 9 s, `light` only after 19.5 s, so
9.5 of its 120 s are in the step above, and may be its slowest 10 s.
With a projector set to **1280 × 720** (two runs of 20 s a scene; pictures per second; 95 % of the gaps, ms):

| Scene | OpenGL on the processor | Processor alone |
|---|---|---|
| light | 33.3, 34.3; 39.0, 38.5 | 44.0, 40.0; 33.0, 35.9 |
| field | 27.6, 27.7; 45.5, 45.3 | 36.1, 35.3; 38.6, 37.9 |
| waves | 29.9, 30.7; 42.1, 40.8 | 28.8, 31.1; 45.2, 41.5 |

2 of 6 and 4 of 6 keep 30 and 40: better, `waves` still not. A graphics card has not been measured.

**Keys, with that wall.** `keys --times 4`, two runs each, old and new in turn; longest of eight, in ms, old → **new**.
Old is here 2c7e724, the merge of #71: the last program before the keys were changed (#72), with the tool of #72 laid beside it, for 853c0ad has no such command. Its files name no commit:

| Scene | B with E, OpenGL | B with E, processor | B after E, OpenGL | B after E, processor | Q after E, OpenGL | Q after E, processor |
|---|---|---|---|---|---|---|
| light | 28 → **29** | 29 → **28** | 57 → **75** | 93 → **64** | 49 → **50** | 84 → **51** |
| field | 30 → **26** | 34 → **21** | 76 → **72** | 155 → **101** | 61 → **72** | 132 → **78** |
| waves | 407 → **26** | 356 → **27** | 315 → **87** | 342 → **66** | 317 → **78** | 365 → **91** |
| orbits | 31 → **29** | 33 → **22** | 65 → **57** | 119 → **96** | 51 → **54** | 118 → **52** |
| shoal | 297 → **30** | 269 → **28** | 208 → **84** | 240 → **68** | 254 → **66** | 279 → **135** |
| symmetry | 32 → **26** | 31 → **20** | 60 → **69** | 113 → **69** | 61 → **52** | 82 → **53** |
| garden | 106 → **28** | 134 → **22** | 136 → **92** | 215 → **94** | 90 → **78** | 224 → **83** |

The price as before: the question of `waves` comes 0.5 to 0.6 s after E (median of a run) instead of 0.3 to 0.4 s, that of `shoal` 0.4 instead of 0.2 to 0.3 s.
Real keys, typed into the laptop's window through the X server, B 2 to 11 ms after E, no wall, 18 runs in `light`, `field` and `waves`: dark 34 to 65 ms after the first key, and with Q right after E the program had ended 167 to 274 ms after E.

**30 minutes, both renderers, with that wall** (`soak --minutes 30 --display 1`, with and without `--renderer cpu`; real time, all seven scenes in turn, written traces, keys by chance every 2 to 9 seconds):

| | OpenGL on the processor | Processor alone |
|---|---|---|
| Pictures; per second on average; 95 % of the gaps; longest gap | 51,713; 28.7; 49 ms; 266 ms | 54,846; 30.5; 53 ms; 303 ms |
| Memory after 5 minutes, most, at the end | 401.6, 401.9, 401.9 MB | 241.6, 252.0, 237.6 MB |
| Threads of Python, handles, from minute 5 to the end | 1, 9 | 1, 8 |
| Textures, buffers, programs, from minute 5 to the end | 114, 4, 19 | none |
| Keys by chance: all; changes of scene; resets | 326; 25; 26 | 325; 25; 26 |
| Faults | none | none |

No fault, no growth. 95 % of the gaps within 40 ms are missed over the seven scenes, as in the pilots. The memory of the first column is this program's OpenGL without a graphics card, not that of a card.

## What is not known
A Windows laptop with somebody in front of it, two screens and 150 %; a real webcam; a graphics card; a projector; two hours in a warm laptop; more than one person in the picture; a hand that moves by itself
in front of the real model, with sleeves, gloves, or skin close to the colour behind it. The soak has no real camera: `camera` above ran for
seconds, not for 30 minutes. All delays end where a picture is handed to the system: what the graphics card, the cable and the projector add was never measured.
