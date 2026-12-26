# Studio: what was measured on the computer on which it was made

Not a gate, not a measurement of LiveWall, and nothing about a laptop with a graphics card, a webcam, a projector or a class.
Repeat it on another computer with the commands below, with the Python of `.venv-studio`; each writes a JSON file with the machine, versions,
command and clock.

**Machine.** A virtual computer: Linux 6.18, 4 cores (x86_64) without a graphics card, Python 3.11.18, NumPy 2.4.6, opencv-contrib-python
5.1.0.95, moderngl 5.13.0, glfw 2.11.1, mediapipe 0.10.32. Windows are those of a virtual screen (Xvfb, 1366 × 768). "OpenGL" is Mesa's
llvmpipe here: the processor does the work of a graphics card.

**Version.** `pace`, `camera` and the 30 minutes with OpenGL: the scenes as merged with #67. The rest: commit 303c8cb of #68, where only `orbits`
differs, in what is written beside a hand and near the escape speed. Seeds 1 to 3, written traces of the scenes (`rehearsal` in each file), nothing recorded.

**Clock.** "Real time": the clock of the computer. "Accelerated": time of the scene, as fast as the processor can.

## Against the targets of the order

| Target | Here | Result |
|---|---|---|
| A visible answer near the hand within 2 pictures, against the same seed without a hand | picture 1 in every scene, 3 seeds each | met (written traces) |
| 60 pictures/s at 1280 × 720 | 12 to 26 with OpenGL in the highest step | **missed on this machine** |
| Lower tier: 30 pictures/s, 95 % of the gaps ≤ 40 ms | lowest step, OpenGL: 31 to 52; 95 % of the gaps ≤ 24 to 35 ms, `garden` 48 ms. Processor alone: 16 to 21 | without a camera met in six scenes with OpenGL, missed in `garden` and with the processor alone. With the hand model running (below, "From the camera to the picture") `field` (26 pictures/s, 95 % 45 ms) and `garden` (29, 41 ms) miss it |
| Camera picture → our picture submitted, p95 ≤ 80 ms | hands 120 to 129 ms, body 80 ms | **missed on this machine** (`symmetry` just at the limit) |
| Hand of a silent source gone ≤ 250 ms after its last answer | 228 to 244 ms at 60 pictures/s; up to 407 ms where one picture takes the processor 100 ms and more | met at normal rates, missed when drawing is that slow |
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

## From the camera to the picture
```
python tools/studio_report.py camera --picture a_photo_with_a_licence.jpg
```
A still photograph played as a webcam with 30 pictures/s; the real landmark models of MediaPipe; the real tracker; real windows. Not a real
camera: its own delay, its blur and a dark room are missing. "Delay" is from the arrival of the camera's picture to the moment at which the
picture that used it was handed to the system.

12 s each, lowest step, OpenGL without a graphics card, nothing else running. Hands: a photograph with two open hands. Body (`symmetry`): a portrait
down to the waist. Somebody was found in every picture of all seven runs.

| Scene | Found | Pictures/s | Answers of the model/s | Camera pictures left out/s | Model, ms, 50 % / 95 % | Delay, ms, 50 % / 95 % |
|---|---|---|---|---|---|---|
| field | 2 hands | 26 | 26 | 5 | 56 / 79 | 99 / **128** |
| waves | 2 hands | 34 | 25 | 6 | 56 / 78 | 95 / **123** |
| light | 2 hands | 44 | 21 | 9 | 66 / 89 | 96 / **120** |
| orbits | 2 hands | 36 | 24 | 6 | 58 / 84 | 96 / **122** |
| shoal | 2 hands | 32 | 25 | 5 | 56 / 77 | 96 / **126** |
| symmetry | 7 of 13 joints | 42 | 30 | 0 | 31 / 48 | 58 / **80** |
| garden | 2 hands | 29 | 24 | 6 | 58 / 88 | 95 / **129** |

- Pictures are left out on purpose: the model always takes the newest one, so nothing queues up.
- `symmetry`: wrists, knees and ankles are not in the photograph. They were reported as missing, not guessed.
- An earlier run with other programs on the same 4 cores: 15 pictures/s and 216 ms for `waves`, 11 and 328 ms for `symmetry`. A laptop that is
  busy with something else is slow in the same way.

## A source that falls silent
```
python tools/studio_report.py silence
```
From the last answer to the first picture without that hand, real time, in the middle of a pinch, six scenes (the body of `symmetry` has its own
test), while other programs kept the 4 cores more than busy. Limit in the program: 210 ms and then the next picture.

| | ms |
|---|---|
| 60 pictures/s | 228 to 244 |
| as fast as the processor draws 960 × 540 | 240 to 407 |

The force and the ring of the hand are gone then. In `field` and `waves` its light fades for another half second; it moves nothing.

With Penumbra (real engine, sender killed): hands gone after 200 to 217 ms, wall black after 400 to 417 ms (`integrations/penumbra/studio/README.md`).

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

## What is not known
Windows; a real webcam; a graphics card; a projector; two hours in a warm laptop; more than one person in the picture. The soak has no real
camera: `camera` above ran for seconds, not for 30 minutes.
