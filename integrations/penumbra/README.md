# Replay in Penumbra (optional)

`python -m livewall replay --renderer penumbra` sends the recorded throw to a small
[Penumbra](https://github.com/alexanderalber/penumbra) project that draws it as a diagram, in a window or on the
projector. Nothing else in LiveWall needs Penumbra: without it, use the replay as it is (`--renderer native`), and delete
this folder if you like. Penumbra gets the throw only after the recording. It never sees the camera, and it must not run
while a throw is recorded, a calibration is made or a delay is measured.

It is a diagram and says "Sơ đồ". Its places are not the places on the wall.

| File | |
|---|---|
| `project/` | the Penumbra project: `project.ron`, `receiver.wgsl` (who is sending, what counts), `diagram.wgsl` (the picture), `stack.wgsl` (two words in one input) |
| `packet.schema.json` | the format of a packet; the text of `livewall/replay/udp.py` says what the fields mean |
| `fixtures/` | packets as the sender writes them, and packets that are wrong |
| `test_engine.py` | the project in the real Penumbra; needs only the program, no screen and no graphics card |

## On the Windows laptop (PowerShell)

Steps 1 to 3 once. Nothing in this section has been tried on Windows yet.

1. Download `penumbra-0.12.0-windows-x64.zip` (or later) from
   <https://github.com/alexanderalber/penumbra/releases/latest>, unpack it, for example to `C:\penumbra`. The program is
   not signed: "More info", "Run anyway". It needs Windows 10 or 11 and a graphics card with DirectX 12 or Vulkan.
2. Copy the project out of this repository. Penumbra writes into the folder that it opens (the place of the window, for
   example):
   ```
   Copy-Item -Recurse integrations\penumbra\project $HOME\livewall-diagram
   ```
3. Test this version with it, on your graphics card. No window opens and no display is used. It takes about five minutes:
   ```
   $env:PENUMBRA = "C:\penumbra\penumbra.exe"
   $env:PENUMBRA_ARGS = "--size 640x360"
   $env:PENUMBRA_PICTURES = "$HOME\penumbra-pictures"
   python -m pytest -s integrations/penumbra
   ```
   (`pip install pytest` if it is missing.) If a test fails, do not use this version for a class. Keep the output and the
   pictures.
4. Start Penumbra. Its editor opens, and a second window with "Chờ dữ liệu":
   ```
   C:\penumbra\penumbra.exe --project $HOME\livewall-diagram
   ```
5. In a second PowerShell, in the folder of LiveWall:
   ```
   python -m livewall replay --log throw.csv --calib room.json --speed 0.25 --renderer penumbra --port 7000
   ```
   The keys are the ones of the native replay and work in the LiveWall window. The Penumbra window must show "Sơ đồ", the
   frame and the ball. LiveWall says how many packets it sent. That is no proof of a picture: look.

**On the projector.** End every other LiveWall command first. In the editor of Penumbra select the node `projector`, open
the list of `display`, choose the projector by its name, then turn on `active`. The id there (`EPSON PJ [SECA519] @ ...`)
is the one that Penumbra's `output.list` shows. It is not the number of LiveWall's `--display 1`. The project comes with no
display, and Penumbra opens none by itself. Turn off `active` before the next recording: only one program may use the
projector.

**It shows "Chờ dữ liệu" while the replay runs.** The two programs do not meet. Ask Penumbra, while it runs:
```
C:\penumbra\penumbra-cli.exe ctl net.status
C:\penumbra\penumbra-cli.exe ctl node.list problems=true
```
`net.status` must say `"open": true`, and `bytes_in` must grow. If the port is in use, end the other program or change
`port` on the node `packets` and `--port` together. An `"error"` on `receiver` or `diagram` means that this version of
Penumbra does not fit. Then use `--renderer native`. A `"warning"` on `receiver` that `packets` has no channel `u` or
`vx_mps` is no fault: LiveWall does not send what it does not know, and nothing was measured yet.

Look also at the status bar of Penumbra: its clock must run (the button says "Pause"). After a crash it starts stopped. With
a stopped clock nobody can tell whether data is still coming, so the picture goes empty.

## What is tested, and what is not

Tested on Linux with Penumbra 0.12.0, commit 06a93443dc, built from source, with software rendering (llvmpipe) and without
a window. It needs 0.12.0 or later: older versions have no shader with two outputs and no `format` on a shader.
`test_engine.py` does it again, with the real sender:

| | what was checked |
|---|---|
| Pictures (1920 x 1080) | nobody sends yet, a position, a moved one with its line, a gap, the line after the gap, pause, outside, reset, black, calculated data and data from a film (each called so), arrow with and without a valid speed, killed sender: the place of the ball to 1.5 pixels, the frame, the line, every word |
| Packets | late, doubled, out of order, the count that starts again at 0, an older session, a newer one, another version of the format, a goodbye, a reset of the receiver |
| Time | a killed sender: empty 183 to 200 ms after the last packet in five runs at 60 pictures per second (small picture). A paused one stays. A goodbye: at once. A stopped clock: empty when looked at after five seconds (it takes 100 more packets, so two to four seconds) |
| Program | replies, `net.status`, `node.list` with problems, the log, a port that is in use, every node and parameter that the project uses (`-k this_version`) |

Tried once by hand in a virtual screen (Xvfb): the window of `preview`, the real command with its keys, `penumbra-cli`, and
that `projector` without a display opens nothing even when `active` is on.

Not tested: Windows, Direct3D, a real graphics card, how fast it is there, a projector, the released zip.

Limits that stay:

- Loopback UDP loses a packet when Penumbra is too slow to read. The next packet has everything, so the picture is right
  again then. Positions in between are missing in the line, and it is broken where more than 0.1 s of the recording are
  missing.
- A computer that draws slowly is late with everything, with "Chờ dữ liệu" too. With one picture per second (software
  rendering) an old picture was still there three seconds after the sender was killed.
- If the clock of Penumbra is stopped and LiveWall is killed within those seconds, the last picture stays.
- Every program on this computer can send to the port. The receiver ignores late, doubled and older packets, not a liar.
- While you drag the LiveWall window, Windows stops its loop. No packet comes, so Penumbra says "Chờ dữ liệu" until you let
  go, and the line starts again.

## Licences

This project, its shaders and the test are part of LiveWall (Apache-2.0). They were written for it. Nothing of Penumbra is
copied into this repository. Penumbra is (c) 2026 Alexander Alber, MIT or Apache-2.0, and is downloaded by the user. The
words are drawn with the Inter typeface that comes with Penumbra (SIL Open Font License 1.1); no font is shipped here.
