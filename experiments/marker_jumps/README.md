# Marker jumps (not merged, see docs/PROGRESS.md › Tried and failed and docs/QUESTIONS.md Q-17)

Run from the repository's root, one room per call or several seeds for `pull.py`:

    PYTHONPATH=.:tests python experiments/marker_jumps/pull.py 62006 62003
    PYTHONPATH=.:tests python experiments/marker_jumps/light_sweep.py 62006

- `pull.py`: how far a disc of our light beside a resting ball pulls the measured centre. No loop.
- `light_sweep.py`: markers more than 1.5 cm off in the closed loop, resting and slowly rolling ball, our light 0.25-1.5 times the room's.
  With `OWN_LIGHT_SD_M = 0` in `livewall/app.py` this branch draws the same markers as main 84dde24.
