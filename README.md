# LiveWall — Tường vật lý sống

A wall that answers motion: a camera tracks a student's body or a real ball, and the wall draws the
trajectory, velocity and live graphs next to the student's prediction. Built first as the
instrument for a study of how much latency and tracking error children tolerate in embodied,
projected physics (docs/STUDY_PROTOCOL.md), then as a classroom product.

**Status:** M0 harness. Software only; the projector arrives at M6. Latest numbers:
[`reports/BENCH.md`](reports/BENCH.md).

```bash
pip install -e ".[dev]"
pytest -q -m "not acceptance"     # harness unit tests
python -m livewall bench          # all benchmarks + acceptance gate table
python -m livewall demo --scene projectile --delay-ms 0
python -m livewall demo --scene projectile --delay-ms 300 --out reports/demo_300ms.mp4
```

| Doc | What |
|---|---|
| docs/SPEC.md | what is built, conventions, modes, milestones |
| acceptance.yaml + docs/ACCEPTANCE.md | quantitative gates and metric definitions |
| docs/STUDY_PROTOCOL.md | Study A (thresholds) and Study B (learning) |
| docs/LATENCY_MEASUREMENT.md | glass-to-glass method for the hardware phase |
| docs/DECISIONS.md | decisions and open questions |
| AGENTS.md | rules and backlog for coding agents |

## Tóm tắt
- **Mục tiêu:** phần mềm làm trước, đo được mọi thứ bằng dữ liệu tổng hợp có đáp án chuẩn.
  Máy chiếu chỉ đấu nối ở M6.
- **Chỉ tiêu:** mọi chỉ tiêu nghiệm thu nằm trong `acceptance.yaml`. Chỉ tiêu đạt hay trượt do lệnh
  `bench` quyết định, không do người hay agent tự khai.
- **Bài công bố:** nhắm vào ngưỡng độ trễ và sai số theo vết chấp nhận được với học sinh. Đây là
  khoảng trống chưa có nghiên cứu nào đo.
