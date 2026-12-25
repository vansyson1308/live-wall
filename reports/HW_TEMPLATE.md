# TEMPLATE, not a result: copy to `reports/HW_<date>.md` and fill in

Every field below is empty on purpose. A value that was not measured stays empty, with the reason beside it. No names of people, no addresses, no serial numbers, no film files.

| | |
|---|---|
| Date, room (a code, not an address) | |
| Commit (`git rev-parse HEAD`) | |
| Visit (folder name in `runs/`) | |
| Laptop model, Windows version, on mains power? | |
| Webcam model, USB port, size and fps measured by `doctor` | |
| Projector model, native size, distance | |
| Picture width: expected by `calibrate` … m, by tape … m | |
| Marks by tape: four sides and both diagonals (m) | |
| Phone model, film setting | |
| Wall colour, light | |
| Ball: diameter measured (mm), weight if known (g) | |
| `doctor`: number of failed / warning / unavailable lines, and which | |

## Results: copy the last lines that the command printed

| Gate | Command | Result | Limit | Complete? If not, why |
|---|---|---|---|---|
| AC-6.1 | `dot-check`, line `FOR AC-6.1` | mean … camera px of a picture 1280 px wide (… cm on the wall), dots found … of 24, within / over the limit, MOVED or NOT IN PLACE: yes / no | ≤ 3 px | |
| none | `calibrate`, fit of the lines (RMS), not AC-6.1 | … projector px | | |
| AC-6.2 | `g2g`, game mode on | p95 … ms, median … ms, n … | p95 ≤ 60 ms | |
| AC-6.3 | the same film | SD … ms | ≤ 8 ms | |
| AC-6.2/6.3 | `g2g`, game mode off | p95 … ms, SD … ms, median … ms | | |
| AC-6.4 | `compare`, pendulum | median … cm, missing … %, offset … ms | ≤ 2 cm | |
| AC-6.4 | `compare`, roll there and back | | ≤ 2 cm | |
| AC-6.4 | `compare`, throws (one row for each film) | | ≤ 2 cm | |
| AC-6.6 | `scale-check`, this room only | RESULT: …, horizontal … %, vertical … %, crosses on the marks (y / n / not asked) … | ≤ 2 %, three rooms | |
| AC-6.5, 6.7, 6.8 | not part of this visit | | | |

Which film belongs to which log (write it down at once, after every `q`):

| Log | Film | Motion | What the last lines said ("for compare", gaps, "slower than the camera") | p50 / p95 / max ms, camera fps | `compare`: result or reason of the refusal |
|---|---|---|---|---|---|
| positions1.csv | none | ball held at the two extra marks | | | not used |
| positions2.csv | | | | | |
| positions3.csv | | | | | |
| positions4.csv | | | | | |

Those times are the program's own work on a picture, **not** a latency from camera to wall.

Tape comparison of the two extra marks (no clock, no film):

| Mark | tape x, y (m) | x, y read on the laptop, ball still (m) | difference (cm) |
|---|---|---|---|
| A | | | |
| B | | | |

Game mode left on or off at the end: …  `dot-check` again after the last change of the mode, line `FOR AC-6.1`: …
Delay typed into `--motion-to-photon-ms`: … ms, measured or assumed: …

## What was seen
- The ring: trails, runs ahead, not shown (where, how often):
- What the program refused, with its own words:
- What was repeated, and why:
- Files kept (names only) and where the originals are backed up (not here):
