"""`python -m livewall compare`: is the ball where the log says it is? A film against the position log (AC-6.4). Agent-owned.

    python -m livewall compare --video film.mp4 --log roll.csv --calib room.json

A phone next to the webcam films the ball while `app --projector room.json --log-positions roll.csv` writes where the
system measured it. The operator clicks the ball's centre in 200 frames of the film; the median distance between
click and log is AC-6.4. The procedure is section 5 of docs/HANDOFF.md. One film and one log give one report.

First the clicks, then the log. Which frames are clicked is decided from the film alone, and the clicks are sealed in a
file before the log is opened. The parts, in the order in which they are used:

    film        times of all frames, the phone's clock, any picture by its number
    marks       film pixels to wall metres, from the four tape marks clicked in the film
    selection   which 200 frames, and what replaces one that cannot be used
    clicks      what the operator did, the unfinished file and the sealed one
    window      the only part with a window
    --- the log is opened here ---
    rows        the log as a path in time; which rows are late
    align       one time offset between film and log, or why there is none
    score       distances and their median
    report      the JSON file and the text
    command     the command line

and beforehand, which is no step of it: what the app says about the times of its log when it ends.

With a sealed file there is nothing to click, no window opens, and the same input gives the same report. The files are
<film>.clicks.unfinished.json (work in progress), <film>.clicks.json (sealed) and <film>.<log>.compare.json (report)
beside the film, or where --clicks and --out say. No file is overwritten but the first. Exit codes as in
hardware.py; 0 means measured, whatever the result.

What the number contains: errors of the system, of the clicks (3 to 5 mm), of the marks clicked in film and calibration (one mark
clicked 5 px beside its centre, in a film where the marks fill 60 % of the width: up to 1.4 cm in 1920x1080 and 2.1 cm in
1280x720), and of the two cameras seeing a ball in front of the wall from different places (parallax: 0.3 cm for a ball 10 cm in
front of a wall 3 m away and a phone 10 cm from the webcam, 1.7 cm at 50 cm). Nothing in here can tell these from an error of
the system, so all of them count as one.

What the number does NOT contain: a constant delay of the whole chain, the tracker's included. Film and log have no common clock,
so the delay goes into the time offset (align). A tracker that shows the ball where it was 80 ms ago is 8 cm off at 1 m/s and can
look perfect here. `g2g` measures camera and projector without the tracker; only the green ring in the film shows the tracker's
delay too. The report says so.
"""
