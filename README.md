# LiveWall — Tường vật lý sống

A wall that answers motion: a camera tracks a student's body or a real ball, and the wall draws the
trajectory, velocity and live graphs next to the student's prediction. Built first as the
instrument for a study of how much latency and tracking error children tolerate in embodied,
projected physics (docs/STUDY_PROTOCOL.md), then as a classroom product.

**Status:** every software gate of M1–M5 passes and is signed off (`docs/DECISIONS.md`, D-023); AC-3.1,
3.2 and 5.7 still have to be measured on the reference laptop. M6, the wall itself, has begun: the commands for the first
visit are ready and tested with simulated equipment, no real room has been measured yet.
Latest numbers: [`reports/BENCH.md`](reports/BENCH.md). What to do next: [`docs/HANDOFF.md`](docs/HANDOFF.md) (Vietnamese).

For development and measurements without windows, on any system:
```bash
pip install -e ".[dev]"
pytest -q -m "not acceptance"     # unit tests
python -m livewall bench          # all benchmarks + acceptance gate table
python -m livewall feasibility    # reference implementations vs gates -> reports/FEASIBILITY.md
python -m livewall demo --scene projectile --delay-ms 300 --out reports/demo_300ms.mp4
```

For a visit, on the Windows laptop (PowerShell). It needs the OpenCV that can open windows, so it gets its own environment:
```powershell
py -3.11 scripts\setup_desktop.py
$env:Path = "$PWD\.venv-desktop\Scripts;$env:Path"     # again in every new window
python -m livewall doctor                                # is this computer ready? opens nothing, writes nothing
```

| Command | What for |
|---|---|
| `python -m livewall calibrate --run new --webcam 1 --display 1` | where the projector's picture is, in the camera's and on the wall |
| `python -m livewall dot-check --run last --display 1` | does light land where the calibration says? With dots it did not use |
| `python -m livewall scale-check --run last --display 1` | are the metres right? Against A4 sheets |
| `python -m livewall app --g2g --run last --webcam 1 --display 1` | latency: the wall answers an LED; film it, then `python -m livewall g2g --run last --video FILM --presses N` |
| `python -m livewall app --projector --run last --display 1` | a ring round the ball, and a log of its positions |
| `python -m livewall compare --video FILM --log CSV --calib ROOM.JSON` | is the ball where the log says? Blind clicks in a slow-motion film (AC-6.4) |
| `python -m livewall replay --example` | a recorded throw again, slowly; `--on-wall` at its real place |
| `python -m livewall lesson --example` | guess the top of a throw, throw, look; `--preset pendulum`: where is a pendulum fastest? |

`replay --example` and `lesson --example` need no equipment. None of these commands needs the network; the install does. Optional: `replay --renderer
penumbra` sends a replay to a [Penumbra](https://github.com/alexanderalber/penumbra) 0.12.0 project on the same computer
(`integrations/penumbra/`); so far tried on Linux only.

**Studio**: lessons in light that follow a hand (or a mouse), with question, prediction and explanation. No ball, no calibration; it is no
measurement and is kept apart from the commands above, with its own environment:
```powershell
py -3.11 scripts\setup_studio.py
.\.venv-studio\Scripts\python.exe -m livewall studio --scene field --input mouse
```
or a double-click on `Studio.cmd`. Guide, camera and projector: [`docs/STUDIO.md`](docs/STUDIO.md) (Vietnamese). Tried on Linux, and on a hosted Windows
with a virtual second screen; never yet with a projector or a graphics card. Windows installer for testers, no Python needed: [`docs/studio/UNG_VIEN_R7.md`](docs/studio/UNG_VIEN_R7.md).

| Doc | What |
|---|---|
| docs/SPEC.md | what is built, conventions, modes, milestones |
| acceptance.yaml + docs/ACCEPTANCE.md | quantitative gates and metric definitions |
| docs/STUDY_PROTOCOL.md | Study A (thresholds) and Study B (learning) |
| docs/BUOI_DO.md | the first visit, step by step, with what to do when something goes wrong (Vietnamese) |
| docs/BAI_HOC_DINH_QUY_DAO.md | script for the two lessons (Vietnamese) |
| docs/STUDIO.md, docs/studio/ | Studio: start, camera, projector, trouble, what was tried; a teacher's card per scene (Vietnamese); REPORT.md: speed, delay and long runs as measured |
| tools/studio_report.py, tools/studio_pictures.py | Repeat those measurements, and draw the pictures of every scene and page |
| docs/HARDWARE_RUNBOOK.md | the owner's runbook for the visit |
| docs/LATENCY_MEASUREMENT.md | glass-to-glass method for the hardware phase |
| docs/HANDOFF.md, docs/PROGRESS.md | where things stand; what was tried and what is left |
| docs/DECISIONS.md | decisions and open questions |
| AGENTS.md | rules and backlog for coding agents |

## Tóm tắt
- **Mục tiêu:** phần mềm làm trước, đo được mọi thứ bằng dữ liệu tổng hợp có đáp án chuẩn.
  Máy chiếu chỉ đấu nối ở M6. Hướng dẫn buổi đo đầu tiên: `docs/BUOI_DO.md`.
- **Chỉ tiêu:** mọi chỉ tiêu nghiệm thu nằm trong `acceptance.yaml`. Chỉ tiêu đạt hay trượt do lệnh
  `bench` quyết định, không do người hay agent tự khai.
- **Chống "ăn gian" chỉ tiêu:** file trọng tài được khoá bằng mã băm, agent không được import dữ
  liệu đáp án, QC chạy thêm seed ẩn, và chỉ tiêu đã đạt không được tụt (ratchet).
- **Chỉ tiêu nào cũng làm được:** `feasibility` chứng minh bằng bản cài đặt tham chiếu.
- **Hai điểm đột phá từ bài báo mới:** tự đo tỉ lệ mét bằng "thước tình cờ" (tờ A4, gạch 60 cm,
  quả bóng của bộ kit — theo MAGE, arXiv 2612.17342), có khoảng tin cậy và biết từ chối; và theo vết
  ra khỏi mặt tường (theo cấu trúc WildTrack3D, arXiv 2612.12963) bằng độ sâu từ kích thước quả bóng.
- **Bài công bố:** nhắm vào ngưỡng độ trễ và sai số theo vết chấp nhận được với học sinh. Đây là
  khoảng trống chưa có nghiên cứu nào đo.

## Licence
Apache-2.0, see `LICENSE`. To cite this work, use `CITATION.cff`.
