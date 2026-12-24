# A synthetic throw — not a measurement

`python -m livewall replay --example` shows these files. **No camera, no projector and no ball were used**: the throw is
calculated by `tools/make_replay_example.py` and written by the same functions that write the real files.

| File | What it is |
|---|---|
| `synthetic_throw.csv` | a log as `app --projector --log-positions` writes it, 3.1 s at 60 pictures per second |
| `synthetic_room.json` | a calibration as `calibrate` writes it, marks 3 x 1.5 m, camera and projector a little skewed |
| `synthetic_throw.csv.manifest.json` | says that the two belong together |

In the log: 0.6 s without a ball; the ball held, swung and thrown (highest point 1.26 m); a stretch in which the tracker
only coasts, on the way down; the catch; 0.1 s in which the camera sends nothing; no ball. Measured positions have an error
with an SD of 2 mm per axis. The marker columns are the true path with an SD of 8 mm: no predictor ran.

Do not edit the files: a test compares them with the generator, and the manifest with their SHA-256. Never report a number
from them as a result of LiveWall.
