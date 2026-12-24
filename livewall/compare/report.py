"""From sealed clicks and a log to the result: a dict for the JSON file and lines for the operator. No window.

compare(sealed, clicks_path, log_path, room_path) opens the log, and nothing before it does. The order is that of HANDOFF
section 5: does the log belong to this calibration, can its late rows be told (rows), one time offset (align), the
distances (score). Each step can end the comparison. Then the dict has "result": "refused" with the reason, the numbers
found so far, and no median: a number that rests on nothing is not shown.

In the file there is no NaN and no Infinity (JSON has none). A length that does not exist is null. A median that is
infinite, because at least half of the clicks have no measured position, is {"infinite": true, "cm": null}. The same input
gives the same file: it holds no time of its own, the files that it rests on are named by their SHA-256.

One film, one log, one result. Several trials are several files; nothing here pools them. The comparison with the
limit of AC-6.4 is evidence for the owner, who decides.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np

from livewall import evidence
from livewall.compare import align, score
from livewall.compare import rows as rw
from livewall.compare.marks import to_wall
from livewall.hardware import Refused, read_room
from livewall.poslog import read_log

FORMAT, VERSION = "livewall.compare", 1
LEAST_USED = 0.5             # of the clicks: with more of them beside late rows, the rest is not what was chosen
CLOCK = {"file": "the film's file is in real time",
         "tag": "a slowed-down file, the phone wrote the capture rate into it",
         "argument": "a slowed-down file, the capture rate was TYPED IN: nothing in the film proves it"}


def compare(sealed: dict, clicks_path, log_path, room_path) -> dict:
    out = {"format": FORMAT, "version": VERSION, "result": "refused", "reason": None, "trial": None,
           "film": sealed["film"], "clicks": evidence.describe(clicks_path), "calibration": sealed["calibration"],
           "log": evidence.describe(log_path), "log_belongs_to_calibration": None, "log_notes": None, "clock": sealed["clock"],
           "film_to_wall": sealed["film_to_wall"], "late_rows": None, "offset": None, "score": None,
           "ring_to_ball": ring_to_ball(sealed), "unusable_frames": sealed["selection"]["unusable"], "clicks_audit": None}

    def refuse(why: str) -> dict:
        return out | {"reason": why}

    link, why = evidence.calibration_link(log_path, room_path)
    out["log_belongs_to_calibration"] = {"state": link, "why": why}
    if link == "mismatch":
        return refuse(why)
    if link == "verified":
        out["trial"] = {k: evidence.manifest_of(log_path)[k] for k in ("session", "trial", "complete", "problem")}
    log = read_log(log_path)
    out["log_notes"], made = sorted(set(log.calibration)), str(read_room(room_path).get("made"))
    for note in out["log_notes"]:                             # what the app wrote, also without a manifest
        if made != (there := note.rpartition(" made ")[2].partition(";")[0]):
            return refuse(f"the log was written with a calibration made {there}, and {Path(room_path).name} was made {made}")
    try:
        path = rw.path_of(log)
    except Refused as e:
        return refuse(str(e))
    out["late_rows"] = {"rows": len(log), "late": int(path.late.sum()), "share": float(path.late.mean()),
                        "least_wait_ms": path.least_wait_ms, "median_wait_ms": path.median_wait_ms}
    t = np.array([f["t_s"] for f in sealed["frames"]])
    xy = to_wall(np.array(sealed["film_to_wall"]["H_wall_from_film"]), [f["px"] for f in sealed["frames"]])
    fit = align.find(t, xy, path)
    out["offset"] = {
        "meaning": "time of the log = time of the film + seconds; fitted on the shape of the paths, not on their distance",
        "seconds": fit.offset, "unsure_ms": _times(fit.unsure, 1000), "spread_cm": _times(fit.spread, 100),
        "constant_part_cm": None if fit.bias is None else [100 * v for v in fit.bias], "clicks_fitted": fit.clicks,
        "next_best": None if fit.rival is None else {"seconds": fit.rival[0], "spread_cm": 100 * fit.rival[1]},
        "log_seconds_per_film_second": fit.rate}
    if fit.problem:
        return refuse(fit.problem)
    e = score.errors(path, t, xy, fit.offset)
    out["clicks_audit"] = [
        {"frame": f["frame"], "film_s": f["t_s"], "click_m": xy[i].tolist(), "log_s": float(e.t[i]),
         "log_rows": None if e.rows[i, 0] < 0 else e.rows[i].tolist(), "state": str(e.state[i]),
         "log_m": e.xy[i].tolist() if e.state[i] == rw.MEASURED else None,
         "distance_cm": 100 * float(e.distance[i]) if e.state[i] == rw.MEASURED else None}
        for i, f in enumerate(sealed["frames"])]
    used, found = int(e.used.sum()), e.state == rw.MEASURED
    if used < LEAST_USED * len(t):
        return refuse(f"{len(t) - used} of {len(t)} clicks lie beside late rows of the log: this computer was too busy")
    middle = score.median(e.distance)
    out["score"] = {
        "clicks": len(t), "beside_a_late_row": len(t) - used, "used": used, "missed": used - int(found.sum()),
        "missed_share": 1 - float(found.sum()) / used,
        "why_missed": {str(k): n for k, n in sorted(Counter(e.state[e.used & ~found]).items())},
        "median": tagged(middle), "median_range": [tagged(v) for v in fit.medians],
        "limit_cm": 100 * align.LIMIT_M,                      # null: the limit lies inside of the range, nobody can say
        "within_limit": None if fit.medians[0] <= align.LIMIT_M < fit.medians[1] else bool(middle <= align.LIMIT_M),
        "diagnostic_median_of_the_measured_ones_cm": 100 * score.median(e.distance[found])}
    return out | {"result": "measured"}


def tagged(v: float) -> dict:
    return {"infinite": not np.isfinite(v), "cm": 100 * float(v) if np.isfinite(v) else None}


def _times(v, factor):
    return None if v is None else factor * v


def ring_to_ball(sealed: dict) -> dict | None:
    """Where the green ring's centre was clicked too: its distance from the ball's in the same frame. No log, no clock."""
    both = [f for f in sealed["frames"] if f["ring_px"] is not None]
    if not both:
        return None
    H = np.array(sealed["film_to_wall"]["H_wall_from_film"])
    d = np.linalg.norm(to_wall(H, [f["ring_px"] for f in both]) - to_wall(H, [f["px"] for f in both]), axis=1)
    return {"note": "diagnostic, not AC-6.4", "frames": len(both), "median_cm": 100 * float(np.median(d)),
            "p95_cm": 100 * float(np.percentile(d, 95))}


def lines(r: dict) -> list[str]:
    """What the operator reads."""
    clock, wall, link = r["clock"], r["film_to_wall"], r["log_belongs_to_calibration"]
    out = [f"film {r['film']['name']}: {r['film']['frames']} frames, {clock['capture_fps']:.1f} per second "
           f"({CLOCK[clock['source']]}), {clock['dropped_frames']} lost frames",
           f"one pixel on a mark is worth {wall['one_px_on_a_mark_cm']:.2f} cm; the marks at the end of the film are "
           f"{wall['marks_moved_cm']:.2f} cm from where they were at its beginning"]
    if r["unusable_frames"]:
        why = Counter(f["why"] for f in r["unusable_frames"])
        out.append(f"{len(r['unusable_frames'])} frames replaced: " + "; ".join(f"{k} ({n})" for k, n in why.most_common()))
    if link["state"] != "verified":
        out.append(f"{'WARNING: UNVERIFIED' if link['state'] == 'unverified' else 'MISMATCH'}: {link['why']}")
    out += [f"WARNING: {n}. That is right only if it is the same camera with a new number, and it was not moved"
            for n in r["log_notes"] or () if ";" in n]
    if r["trial"] and not r["trial"]["complete"]:
        out.append(f"WARNING: the log ends early: {r['trial']['problem']}")
    if late := r["late_rows"]:
        out.append(f"log {r['log']['name']}: {late['rows']} rows, {late['late']} late ones left out "
                   f"({100 * late['share']:.1f} %); smallest wait {late['least_wait_ms']:.1f} ms, median "
                   f"{late['median_wait_ms']:.1f} ms")
    if ring := r["ring_to_ball"]:
        out.append(f"ring to ball in the same film frame: median {ring['median_cm']:.1f} cm in {ring['frames']} frames "
                   "(diagnostic, not AC-6.4)")
    if r["result"] != "measured":
        return out + [f"REFUSED: {r['reason']}"]
    fit, s = r["offset"], r["score"]
    x, y = fit["constant_part_cm"]
    out += [f"time of the log = time of the film {fit['seconds']:+.4f} s, known to +-{fit['unsure_ms']:.1f} ms; what is left "
            f"besides a constant part of ({x:+.1f}, {y:+.1f}) cm: {fit['spread_cm']:.1f} cm",
            f"{s['clicks']} clicks, {s['beside_a_late_row']} beside a late row and not used, {s['used']} used; {s['missed']} of "
            f"them ({100 * s['missed_share']:.1f} %) have no measured position and count as infinitely far"
            + "".join(f"; {k}: {n}" for k, n in s["why_missed"].items()),
            f"diagnostic only, the median of the {s['used'] - s['missed']} measured ones: "
            f"{s['diagnostic_median_of_the_measured_ones_cm']:.2f} cm"]
    low, high = (_cm(v) for v in s["median_range"])
    verdict = {True: "within the limit", False: "over the limit",
               None: "at the limit: the clocks are not known well enough to say on which side"}[s["within_limit"]]
    return out + [f"RESULT of this trial: median distance {_cm(s['median'])} ({low} to {high} for all that the clocks can do); limit "
                  f"{s['limit_cm']:.0f} cm: {verdict}. Evidence for the owner's review of AC-6.4, not a sign-off"]


def _cm(v: dict) -> str:
    return "infinite" if v["infinite"] else f"{v['cm']:.2f} cm"
