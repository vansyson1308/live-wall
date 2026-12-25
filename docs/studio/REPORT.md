# Studio: what was measured on the computer on which it was made

Not a gate, not a measurement of LiveWall, and nothing about a laptop with a graphics card, a webcam, a projector or a class.
Repeat it on another computer with the commands below; each writes a JSON file with the machine, versions, command and clock.

**Machine.** A virtual computer: Linux 6.18, 4 cores (x86_64) without a graphics card, Python 3.11.18, NumPy 2.4.6, opencv-contrib-python
5.1.0.95, moderngl 5.13.0, glfw 2.11.1, mediapipe 0.10.32. Windows are those of a virtual screen (Xvfb, 1366 × 768). "OpenGL" is Mesa's
llvmpipe here: the processor does the work of a graphics card.

**Clock.** "Real time": the clock of the computer. "Accelerated": time of the scene, as fast as the processor can.

## Against the targets of the order

| Target | Here | Result |
|---|---|---|
| A visible answer near the hand within 2 pictures, against the same seed without a hand | picture 1 in every scene, 3 seeds each | met (written traces) |
| 60 pictures/s at 1280 × 720 | @PACE60@ | **missed on this machine** |
| Lower tier: 30 pictures/s, 95 % of the gaps ≤ 40 ms | @PACE30@ | @PACE30R@ |
| Camera picture → our picture submitted, p95 ≤ 80 ms | @CAM80@ | **missed on this machine** |
| Hand of a silent source gone ≤ 250 ms after its last answer | 236 ms at 60 pictures/s; up to 314 ms where one picture takes the processor up to 100 ms | met at normal rates, missed when drawing is that slow |
| Every scene 20 times, no growth | memory after 4 rounds = memory after 20 in all 7 scenes, 1 thread, 4 handles | met (accelerated) |
| 30 minutes, mixed scenes, without a graphics card | no fault, no number that is not finite, 1 thread, 7 handles from the beginning to the end | met |

## Answer to a hand
```
python tools/studio_report.py response
```
Two runs from one seed, 960 × 540 drawn by the processor, 60 pictures/s of scene time (accelerated). The hand comes in; the first picture in which
more than 6 grey levels differ from the run without a hand, and how far from the hand (heights of the picture) the nearest change is.

| Scene | Picture | Distance, seeds 1, 2, 3 |
|---|---|---|
| field | 1 | 0.003, 0.003, 0.003 |
| waves | 1 | 0.004, 0.002, 0.002 |
| light | 1 | 0.002, 0.002, 0.002 |
| orbits | 1 | 0.009, 0.009, 0.011 |
| shoal | 1 | 0.004, 0.008, 0.005 |
| symmetry | 1 | the whole outline of the body |
| garden | 1 | 0.104, 0.105, 0.104 (the sun lights the forest) |

This says that the program answers at once. How long light takes to follow a real hand on a real wall can only be filmed: `docs/STUDIO.md`, section 8.

## Pictures per second
```
python tools/studio_report.py pace --renderer cpu
python tools/studio_report.py pace --renderer gl
```
@PACE@

## From the camera to the picture
```
python tools/studio_report.py camera --picture a_photo_with_a_licence.jpg
```
A still photograph played as a webcam with 30 pictures/s; the real landmark models of MediaPipe; the real tracker; real windows. Not a real
camera: its own delay, its blur and a dark room are missing. "Delay" is from the arrival of the camera's picture to the moment at which the
picture that used it was handed to the system.

@CAMERA@

## A source that falls silent
```
python tools/studio_report.py silence
```
From the last answer to the first picture without that hand, real time, in the middle of a pinch, six scenes (the body of `symmetry` has its own
test). Limit in the program: 210 ms and then the next picture.

| | ms |
|---|---|
| 60 pictures/s | 236 in all six |
| as fast as the processor draws 960 × 540 | 314, 282, 236, 238, 268, 228 |

With Penumbra (real engine, sender killed): hands gone after 200 to 217 ms, wall black after 400 to 417 ms (`integrations/penumbra/studio/README.md`).

## Every scene 20 times
```
python tools/studio_report.py cycles --times 20
```
Accelerated. Begun, played through question and explanation, left; every third time left in the middle of a hand. Drawn by the processor, 480 × 270.

| Scene | MB after 4 | MB after 20 | Most |
|---|---|---|---|
| field | 136.1 | 136.1 | 136.8 |
| waves | 147.2 | 147.2 | 147.2 |
| light | 143.5 | 143.5 | 143.5 |
| orbits | 143.5 | 143.5 | 143.5 |
| shoal | 144.6 | 144.6 | 144.6 |
| symmetry | 145.8 | 145.8 | 145.8 |
| garden | 146.9 | 146.9 | 146.9 |

## 30 minutes of the whole program
```
python tools/studio_report.py soak --minutes 30 --renderer cpu
```
Real time, real windows, written traces of all seven scenes one after the other, and an operator who presses a key by chance every 2 to 9 seconds
(black, pause, reset, scene, pin, wall, mouse, help, brightness, calm). Other programs were running on the same 4 cores.

| | |
|---|---|
| Pictures | 28,359; median 15.6 per second, median of the 95 % gap 117 ms, longest gap 624 ms |
| Memory | 304.6 MB after 5 minutes, most 318.3 MB, 286.6 MB at the end |
| Trend | +31 MB per hour over minutes 5 to 30, but −8 MB per hour over minutes 15 to 30: it rose in steps while scenes were met for the first time, then stood still |
| Threads, handles | 1 and 7, from the beginning to the end |
| Faults | none |

@GLSOAK@

## What is not known
Windows; a real webcam; a graphics card; a projector; two hours in a warm laptop; more than one person in the picture. The soak has no real
camera: `camera` above ran for seconds, not for 30 minutes.
