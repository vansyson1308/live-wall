"""Playing a recorded position log again for the class (docs/SPEC.md §3). Agent-owned (system side).

    timeline.py   the recorded trial: what was measured at source time t. Pure
    playback.py   which source time is on now: play, pause, seek, speed. Pure, the clock is an argument
    draw.py       (trial, state) -> picture. Pure
    glyphs.py     Vietnamese text in a picture, without a font on the computer
    spatial.py    wall point <-> projector pixel: the layout for the path at its real place on the wall
    check.py      may it be drawn there? Two crosses, and what the operator says
    main.py       `python -m livewall replay`: windows, keys, PNG files

No camera, no tracker. Only udp.py sends anything, to Penumbra on this computer. No other command imports this package.
"""
