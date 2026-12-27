# The field of the Studio in Penumbra (optional)

`python -m livewall studio --scene field --renderer penumbra --port 7015` runs the lesson "Vũ điệu lực hút" as usual, in a
small window on the laptop, and lets [Penumbra](https://github.com/alexanderalber/penumbra) draw the wall. Nothing else in
LiveWall needs Penumbra. The Studio draws all its scenes by itself (`--renderer auto`), and this folder can be deleted.

- **One authority for the hands.** The Studio reads mouse, trace or webcam, and it alone runs the lesson. Penumbra gets
  numbers: where the two sources are, how strong they are, which question, which page, where the arrows begin and end. No
  picture, no name, nothing of a person. The project has no camera node.
- **The lights are live.** Penumbra moves its own 12288 lights by the same law (`stars.wgsl`), from the places in the
  packets. No packet holds a light, and nothing is played back.
- **The lesson is the same.** The question, the answer and the arrows come from the frozen state of the Studio. So does the
  mark in the middle when the grain lies beside it, and the line at the foot that says what was changed for the question.
- **Version 2 of the format** (round 6) has four fields more. A copy of the project that was made before does not understand it
  and stays black: take a new copy (step 2 below).

This is not the project of the recorded throw (`../project`). It has its own format, version and port, and the two do not
understand each other's packets.

| File | |
|---|---|
| `project/` | the Penumbra project. `receiver.wgsl`: who sends, what counts, when it goes black. `stars.wgsl`: the lights. `threads.wgsl`, `places.wgsl`: where a light begins. `dots.wgsl`, `streaks.wgsl`, `trail.wgsl`, `night.wgsl`, `light.wgsl`, `bright.wgsl`: how they look. `wall.wgsl`: arrows, plates, words. `preview.wgsl`: the same with a word for the operator |
| `project/words.png` | every sentence of the lesson in the typeface of the Studio, made by `tools/make_penumbra_words.py` |
| `packet.schema.json` | the format of a packet; the text of `livewall/studio/penumbra.py` says what the fields mean |
| `fixtures/` | packets as the Studio writes them, and packets that must be refused |
| `test_engine_studio.py` | the project in the real Penumbra; needs only the program, no screen and no graphics card |

## On the Windows laptop (PowerShell)

**UNVERIFIED: nothing in this section has been tried on Windows.** Do it after the measurements (R4) are closed, not
between them. Get Penumbra 0.12.0 as in step 1 of [the other guide](../README.md#on-the-windows-laptop-powershell). Then, in
the folder of the Studio:

1. Once: test the project on your graphics card. No window opens.
   ```
   $env:PENUMBRA = "C:\penumbra\penumbra-0.12.0-windows-x64\penumbra.exe"
   $env:PENUMBRA_ARGS = "--size 640x360"
   $env:PENUMBRA_PICTURES = "$HOME\penumbra-studio-pictures"
   .\.venv-studio\Scripts\python.exe -m pytest -s integrations/penumbra/studio
   ```
   `No module named pytest`: `.\.venv-studio\Scripts\python.exe -m pip install pytest` once, with the internet. The Studio itself does
   not need it. If a test fails, do not use Penumbra for a class: `--renderer auto` has the whole lesson.
2. Every time: start Penumbra with a **new copy** of the project. Its editor opens, and a window that says "Chưa nhận được
   Studio".
   ```
   $copy = "$HOME\livewall-studio-$(Get-Date -Format yyyyMMdd-HHmmss)"
   Copy-Item -Recurse integrations\penumbra\studio\project $copy
   C:\penumbra\penumbra-0.12.0-windows-x64\penumbra.exe --project $copy
   ```
   A copy that was used before remembers the display you chose and that it is on: it would take the projector without a
   question. A new copy knows none.
3. In a second PowerShell, first with the mouse, then with a webcam that looks at the person (for now only an adult who agreed,
   docs/STUDIO.md, section 10):
   ```
   .\.venv-studio\Scripts\python.exe -m livewall studio --scene field --input mouse --renderer penumbra --port 7015
   .\.venv-studio\Scripts\python.exe -m livewall studio --scene field --input hands --webcam 0 --renderer penumbra --port 7015
   ```
   It asks whether the projector is free: `c` and Enter if no other program uses it. Move the pointer over the picture in the window of the
   Studio. The lights in the window of Penumbra must follow. All keys work in the window of the Studio.
4. **Rehearse the way back before a class comes:** press B in the Studio (Penumbra goes black), B again, then close the
   window with the command of the Studio while the lights move. The window of Penumbra must lose the hands and say "Chưa nhận
   được Studio" within half a second.
5. On the projector: select the node `projector` in the editor, choose the projector **by its name** in the list `display`,
   check that it is not the laptop, then turn on `active`.

**One program covers the wall.** `--renderer penumbra` refuses `--display` and `--display-pos`. While it runs, every other
LiveWall command that needs the projector is refused too.

**Back to the Studio's own picture.** Turn off `active` of `projector` in Penumbra and look at the wall: the desktop of
Windows must be there. Then Q in the Studio, close Penumbra, and start the Studio with `--display N` and without
`--renderer penumbra`. LiveWall cannot see whether Penumbra still covers the wall. Do the same before any measurement.

**If the wall must be dark now.** B in the Studio. If the Studio is gone, the wall is black by itself after 0.4 s, if
Penumbra draws at a normal rate (one that needed 0.9 s for a picture took 2.5 s). A Penumbra that hangs cannot make anything
black, and no program can promise that. So know the button of the projector: "AV mute", "Blank" or "Hide" on its remote
control, or its lens cap.

**"Chưa nhận được Studio" stays.** Both ports must be the same (`port` of the node `packets`, `--port`), and the clock of
Penumbra must run (status bar). While it runs, ask it:
```
C:\penumbra\penumbra-0.12.0-windows-x64\penumbra-cli.exe ctl net.status
C:\penumbra\penumbra-0.12.0-windows-x64\penumbra-cli.exe ctl node.list problems=true
```
Before the first packet the second one warns of many missing channels: that is no fault. The Studio says how many packets it sent. That is no proof of a picture: look.

## What is tested, and what is not

On Linux with Penumbra 0.12.0, commit 06a93443dc, built from source, software rendering (llvmpipe), no window, with the real
session and the real sender of the Studio:

| | what was checked |
|---|---|
| Program | the version, every node loads without a problem, every node and parameter that the project uses exists in this version, no display is opened |
| Pictures (640 x 360) | nobody sends yet, no hand, one hand, two hands, two hands of unequal strength, a pause, the question, a choice, all four pages, the question beside the middle with its reason and its answer, black by key. Words, arrows and sources are compared with what the Studio draws at the same moment |
| Lights | they move in Penumbra while the packets only say where the hands are |
| Packets | late, doubled, out of order, an older and a newer session, the count and the time that begin again at 0, a flag that is `true`, a number that is text, a field that is missing, a wrong checksum, another version: only whole and new ones count |
| A killed sender | `kill -9` of the process that sends, with the receiver at 60 pictures per second: the hands are let go 200 to 217 ms and the wall is black 400 to 417 ms after the last packet, also in the middle of a pause |
| Two clocks | a sender whose clock runs 1 % slower than the one of Penumbra, 40 s: no hand is lost and nothing goes black. The show clock may count the pictures of a display, so it is never quite the clock of the Studio. Up to 2 % are allowed for |
| Others | a goodbye: black at once. A new sender after a killed one is shown. A stopped clock of Penumbra: black, although somebody sends |

UNVERIFIED: Windows, Direct3D, a real graphics card and its speed at 1920 x 1080, a projector, the released zip.

Limits that stay:

- With `--input hands`, the first step of a player (reach out to all four sides) is drawn on the laptop only: no packet says
  anything about it. The operator reads it out and presses E, or skips it with S.
- Time is counted in pictures of Penumbra. At 10 pictures per second "0.4 s" can be 0.5 s. The whole picture takes about
  0.1 s with software rendering, which is why the times above were measured with the receiver alone.
- Below 20 pictures per second the lights move slower than in the Studio: one picture never moves them by more than 0.05 s.
- UDP loses a packet when Penumbra is too slow. The next one has everything, so nothing old stays.
- The lights are not the same ones as in the window of the Studio: same law, same sources, another arrangement.
- Every program on this computer can send to the port. The receiver ignores damaged, late and doubled packets, not a liar.
- Two Studios started in the same second look like one.
- If a sentence of the lesson is changed, `words.png` must be made again. A test compares them. A sentence that is not on the
  sheet is left out; no other one is shown in its place.

## Licences

This project, its shaders, the words and the test are part of LiveWall (Apache-2.0) and were written for it. The typeface of
the words is the one of the Studio (see `NOTICE`). Nothing of Penumbra is copied here. Penumbra is (c) 2026 Alexander Alber,
MIT or Apache-2.0, and is downloaded by the user.
