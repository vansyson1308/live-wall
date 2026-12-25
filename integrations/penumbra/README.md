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

Steps 1 and 2 once, 3 and 4 every time, in the folder of LiveWall. Nothing in this section has been tried on Windows yet.

1. Download `penumbra-0.12.0-windows-x64.zip` from <https://github.com/alexanderalber/penumbra/releases>: version 0.12.0,
   the only one that was tested. "Extract all" to `C:\penumbra`. Everything in the zip is in one folder, so the program is
   `C:\penumbra\penumbra-0.12.0-windows-x64\penumbra.exe`. It is not signed: "More info", "Run anyway". It needs Windows 10
   or 11 and a graphics card with DirectX 12 or Vulkan.
2. Test it with this project, on your graphics card. No window opens and no display is used. It takes five to ten minutes, longer on a slow computer:
   ```
   $env:PENUMBRA = "C:\penumbra\penumbra-0.12.0-windows-x64\penumbra.exe"
   $env:PENUMBRA_ARGS = "--size 640x360"
   $env:PENUMBRA_PICTURES = "$HOME\penumbra-pictures"
   python -m pytest -s integrations/penumbra
   ```
   (`pip install pytest` if it is missing.) If a test fails, do not use Penumbra for a class. Keep the output and the
   pictures.
3. Start Penumbra, always with these three lines. Its editor opens, and a second window with "Chờ dữ liệu":
   ```
   $copy = "$HOME\livewall-diagram-$(Get-Date -Format yyyyMMdd-HHmmss)"
   Copy-Item -Recurse integrations\penumbra\project $copy
   C:\penumbra\penumbra-0.12.0-windows-x64\penumbra.exe --project $copy
   ```
   Penumbra writes into the project that is open, also which display you chose and that it is on. A new copy knows no
   display, its projector is off and its preview is on. Old copies are small, delete them when you like.
4. In a second PowerShell:
   ```
   python -m livewall replay --log throw.csv --calib room.json --speed 0.25 --renderer penumbra --port 7000
   ```
   It starts paused: the Penumbra window shows "Sơ đồ", "Tạm dừng" and the frame, but no ball. Press the space bar in the
   LiveWall window. "Chưa thấy bóng" stays until the first measurement, then the ball must be there. All keys are the ones
   of the native replay and work in the LiveWall window. An arrow key jumps in time and clears the line behind the ball
   on purpose: the line is what was played, not what was jumped over. LiveWall says how many packets it sent. That is no
   proof of a picture: look.

**On the projector.** End every other LiveWall command first. In the editor of Penumbra select the node `projector`, open
the list of `display`, choose the projector by its name, then turn on `active`. The id there (`EPSON PJ [SECA519] @ ...`)
is the one that Penumbra's `output.list` shows. It is not the number of LiveWall's `--display 1`. Turn off `active` before
the next recording and before you quit: only one program may use the projector.

**What LiveWall refuses, and what it cannot see.** While the replay sends, the projector counts as taken, also if Penumbra
shows the picture only in a window. The commands that use the projector (`calibrate`, `app --projector`, `scale-check`,
`lesson`, `replay --display`) are refused then, and this replay while one of them runs. `app --headless` shows nothing and
is not refused. All this ends with the replay (`q`), but Penumbra goes on as long as `active` is on, and no command
notices. Its "Chờ dữ liệu" may cover the wall, or lie hidden behind the picture of LiveWall and go on drawing there. Turn
`active` off in both cases: only that frees the wall.

**A start that takes the projector without a question.** Penumbra does that with a copy that was used before: `display` and
`active` are saved in it. A double click on `penumbra.exe` opens the project of last time, and so does its list of recent
projects. So use step 3 and nothing else, above all before a recording. If the preview window was closed, that is saved too:
turn on `active` of the node `preview`, or start again with step 3.

**It shows "Chờ dữ liệu" while the replay runs.** The two programs do not meet. Ask Penumbra, while it runs:
```
C:\penumbra\penumbra-0.12.0-windows-x64\penumbra-cli.exe ctl net.status
C:\penumbra\penumbra-0.12.0-windows-x64\penumbra-cli.exe ctl node.list problems=true
```
`net.status` must say `"open": true`, and `bytes_in` must grow. If the port is in use, end the other program or change
`port` on the node `packets` and `--port` together. An `"error"` on `receiver` or `diagram` means that this version of
Penumbra does not fit. Then use `--renderer native`. A `"warning"` on `receiver` that `packets` has no channel `u` or
`vx_mps` is no fault: LiveWall does not send what it does not know, and nothing was measured yet.

Look also at the status bar of Penumbra: its clock must run (the button says "Pause"). After a crash it starts stopped. With
a stopped clock nobody can tell whether data is still coming, so the picture goes empty.

## What is tested, and what is not

Tested on Linux with Penumbra 0.12.0, commit 06a93443dc, built from source, with software rendering (llvmpipe) and without
a window. No other version was tried. `test_engine.py` does it again, with the real sender:

| | what was checked |
|---|---|
| Pictures (1920 x 1080) | nobody sends yet, no ball yet, a position, a moved one with its line, a gap, the line after the gap, pause, outside, reset, black, calculated data and data from a film (each called so), arrow with and without a valid speed, killed sender: the place of the ball to 1.5 pixels, the frame, the line, every word |
| Lines | none to another run or epoch when the packets between got lost. None of the throw before when the picture was off while the throws changed |
| Packets | late, doubled, out of order, the count that starts again at 0, an older session, a newer one, another version of the format, a goodbye, a reset of the receiver |
| Time | a killed sender: empty 183 to 217 ms after the last packet in seven runs at about 60 pictures per second (small picture; the machine was busy). A paused one stays. A goodbye: at once. A stopped clock: empty when looked at after five seconds (it takes 100 more packets, so two to four seconds) |
| Program | replies, `net.status`, `node.list` with problems, the log, a port that is in use, every node and parameter that the project uses (`-k this_version`) |

Tried by hand in a virtual screen (Xvfb): the window of `preview`, the real command with its keys, `penumbra-cli`, that
`projector` without a display opens nothing even when `active` is on, that a copy that was used starts with its display and
`active` on, and that a new copy starts without.

Not tested: Windows, Direct3D, a real graphics card, how fast it is there, a projector, the released zip.

Limits that stay:

- Loopback UDP loses a packet when Penumbra is too slow to read. The next packet has everything, so the picture is right
  again then. Positions in between are missing in the line, and it is broken where more than 0.1 s of the recording are
  missing.
- The line grows only while something shows the picture. What was played while `preview` and `projector` were off is missing
  in it.
- A computer that draws slowly is late with everything, with "Chờ dữ liệu" too. With one picture per second (software
  rendering) an old picture was still there three seconds after the sender was killed.
- If the clock of Penumbra is stopped and LiveWall is killed within those seconds, the last picture stays.
- Every program on this computer can send to the port. The receiver ignores late, doubled and older packets, not a liar.
- Fewer than about 5.5 packets per second (one in 0.18 s, `hold` of `receiver`) make the picture flicker to "Chờ dữ liệu"
  and lose its line: LiveWall on a very busy computer, for example. While you drag the LiveWall window, Windows stops its
  loop and no packet comes at all until you let go.
- A session is the second in which the replay was started. Two replays started in the same second look like one: they
  alternate and are joined by lines. A replay that is started again within that second stays invisible until its count of
  packets passes the one before.

## Licences

This project, its shaders and the test are part of LiveWall (Apache-2.0). They were written for it. Nothing of Penumbra is
copied into this repository. Penumbra is (c) 2026 Alexander Alber, MIT or Apache-2.0, and is downloaded by the user. The
words are drawn with the Inter typeface that comes with Penumbra (SIL Open Font License 1.1); no font is shipped here.
