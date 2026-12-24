"""Files that a visit cannot make again: written whole or not at all, and never over another file. Agent-owned.

    refuse_taken(path)            before a device opens: is there something with this name already?
    write_new(path, data)         a finished result under a new name
    checkpoint(path, data)        a file that is rewritten while work goes on (never a finished result)
    forget(path)                  remove a checkpoint: the finished file is there
    write_manifest(path, ...)     what the result rests on, in `<name>.manifest.json` beside it
    manifest_of(path)             that text again, checked against the file
    calibration_link(log, room)   was this log made with this calibration? "verified", "unverified" or "mismatch"
    new_run(root)                 a new folder for one visit

A result gets its name only when all of it is on the disk. If another file has taken the name by then, that file stays
as it is and the result is kept beside it under a name that says so. A link counts as taken, also one that points
nowhere: writing through it would change a file somewhere else.

A manifest is written once, after its file, and names other files by name, size and SHA-256 only: no folder, no user, no
computer. So a file can be moved with its manifest, and a changed or exchanged one is noticed. Files from before
manifests, or made by hand, have none. Then nobody can know what they belong to, and `calibration_link` says so.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import secrets
import time
from pathlib import Path

FORMAT, VERSION = "livewall.manifest", 1
WINDOWS = os.name == "nt"
SHORT_S = 0.01, 0.02, 0.04    # waits for a program that holds the file: a latency test pays them between two presses
LONG_S = 0.05, 0.1, 0.2, 0.4, 0.8                             # ... and for a result, at the end


class Taken(ValueError):
    """There is a file with this name already. It was not touched."""


def refuse_taken(path) -> Path:
    """Path(path); Taken if anything has this name (a link that points nowhere too), ValueError without its folder."""
    p = Path(path)
    if os.path.lexists(p):
        raise Taken(f"{p} is there already and is not overwritten: give another name")
    if not p.parent.is_dir():
        raise ValueError(f"cannot write {p}: there is no folder {p.parent}")
    return p


def write_new(path, data) -> Path:
    """Write text or bytes to a new file, at the end of the work: `refuse_taken` is for before. Taken if the name is in
    use by now; OSError if the disk refuses, nothing is left under the name then. `data` cannot be made again, so once
    all of it is on the disk it stays there, whatever comes, also Ctrl-C, and the exception says where."""
    p, data = Path(path), data.encode("utf-8") if isinstance(data, str) else data
    part, kept, written = _passing(p), kept_name(p), False
    try:
        try:
            _write(part, data)
            written = True
            _publish(part, p)
        except OSError as e:
            if not written:                                   # the disk says that it is not whole
                _remove(part)
                raise
            found = _settle(len(data), p, part, kept, written)
            if found is None:
                raise
            if isinstance(e, FileExistsError):
                raise Taken(f"{p} is there already and is not overwritten. This result is in {found}") from None
            raise OSError(e.errno, f"{e.strerror or e}: {p} was not made, but the whole result is in {found}") from e
    except KeyboardInterrupt as e:                            # at any moment, also while a failure is dealt with
        if found := _settle(len(data), p, part, kept, written):
            e.args = (f"the whole result is in {found}",)
        raise
    return p


def _settle(size: int, p: Path, part: Path, kept: Path, written: bool) -> Path | None:
    """After a failure: the file that holds the whole result, if possible under a name that is seen, None if there is
    none. It is known from how far the work got, and not by reading: a file that cannot be read now may be whole. Only
    what is known to be half a file, or a second name, is removed."""
    if not written and _size(part) != size:                   # an interruption right after the last byte: it is whole
        _remove(part)
        return None
    if os.path.lexists(part):
        if _same(part, p):                                    # it has its name, and this one too
            _remove(part)
            return p
        try:
            _while_held(os.replace, part, kept, waits=LONG_S)
            return kept
        except OSError:                                       # then it stays under its passing name
            return part
    return kept if os.path.lexists(kept) else p if _size(p) == size else None


def _size(p: Path) -> int | None:
    try:
        return p.stat().st_size
    except OSError:
        return None


def _same(p: Path, q: Path) -> bool:
    try:
        return os.path.samefile(p, q)
    except OSError:
        return False


def kept_name(path) -> Path:
    """A free name beside a taken one, for what cannot be made again."""
    p = Path(path)
    return p.with_name(f"{p.stem}.kept-{secrets.token_hex(3)}{p.suffix}")


def checkpoint(path, data) -> Path:
    """Replace the file as a whole: a reader, or a crash, finds the old state or the new one. Never a finished file: one
    with a manifest is refused. Never through a link. OSError says where the newest state is if another program holds
    the file: it stays there until the next checkpoint, which puts all that away."""
    p, part = Path(path), _passing(path)
    if p.is_symlink():
        raise Taken(f"{p} is a link and is not written through")
    if os.path.lexists(manifest_path(p)):
        raise Taken(f"{p} is finished, it has a manifest, and is not overwritten")
    data = data.encode("utf-8") if isinstance(data, str) else data
    try:
        _write(part, data)
    except BaseException:
        _remove(part)                                         # the file itself still has the last state
        raise
    older = [q for q in _parts(p) if q != part]
    try:
        _while_held(os.replace, part, p)
    except OSError as e:
        raise OSError(e.errno, f"{e.strerror or e}: {p} cannot be replaced, the newest state is in {part}") from e
    finally:                                                  # the new state is whole, here or there
        for q in older:
            _remove(q)
    return p


def forget(path) -> None:
    """Remove a checkpoint, and what is left of one that could not be replaced: the finished file is there now."""
    for q in (Path(path), *_parts(Path(path))):
        q.unlink(missing_ok=True)


def _passing(path) -> Path:
    """A new passing name in the same folder."""
    p = Path(path)
    return p.with_name(f".{p.name}.{secrets.token_hex(4)}.part")


def _parts(p: Path) -> list[Path]:
    return [q for q in p.parent.iterdir() if re.fullmatch(rf"\.{re.escape(p.name)}\.[0-9a-f]{{8}}\.part", q.name)]


def _remove(p: Path) -> None:
    """Of what is no use any more. That it cannot be removed must not hide why."""
    try:
        p.unlink(missing_ok=True)
    except OSError:
        pass


def _write(part: Path, data: bytes) -> None:
    with open(part, "xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def _while_held(act, *a, waits=SHORT_S):
    """A virus scanner or a sync folder on Windows holds a new file for a moment: PermissionError. Try again, not for
    ever."""
    for s in waits:
        try:
            return act(*a)
        except PermissionError:
            time.sleep(s)
    return act(*a)


def _publish(part: Path, p: Path) -> None:
    """Give `part` the name `p`. FileExistsError if it is taken, also since a moment ago."""
    if WINDOWS:
        _while_held(os.rename, part, p, waits=LONG_S)         # refuses to replace, unlike everywhere else
        return
    try:
        os.link(part, p)
    except FileExistsError:
        raise
    except OSError:                                           # a USB stick (FAT) or a share that has no hard links
        _claim(part, p)
        return
    _remove(part)                                             # if not: a second name does no harm


def _claim(part: Path, p: Path) -> None:
    """The name first, for an empty file that is ours, then the whole file in one step. A second copy might not fit, and
    could end half written. If that fails, or Ctrl-C comes, only the empty file is taken away again: never one that was
    there before, and none with the result in it."""
    there = os.path.lexists(p)
    try:
        open(p, "xb").close()
        os.replace(part, p)
    except BaseException as e:
        if not there and not isinstance(e, FileExistsError) and os.path.lexists(part) and _size(p) == 0:
            _remove(p)
        raise


def tagged(x):
    """The same data for to_json: numpy's numbers as Python's, and the words "infinite", "-infinite" and "not a number"
    for what JSON has no number for."""
    if isinstance(x, dict):
        return {k: tagged(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [tagged(v) for v in x]
    x = x.item() if hasattr(x, "item") else x
    if isinstance(x, float) and not math.isfinite(x):
        return "infinite" if x > 0 else "-infinite" if x < 0 else "not a number"
    return x


def to_json(x) -> str:
    """JSON text of numbers, texts, lists and dicts. ValueError for NaN and infinity: JSON has none (see `tagged`)."""
    return json.dumps(x, indent=1, ensure_ascii=False, allow_nan=False) + "\n"


# ---------- which file belongs to which
def sha256_of(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def describe(path) -> dict:
    """{"name", "bytes", "sha256"} of a file: enough to know it again, nothing about where it is."""
    p = Path(path)
    return {"name": p.name, "bytes": p.stat().st_size, "sha256": sha256_of(p)}


def new_id() -> str:
    """For a session or a trial: the time in UTC and a random part, e.g. "20261225T090312-4f0a9c"."""
    return time.strftime("%Y%m%dT%H%M%S", time.gmtime()) + "-" + secrets.token_hex(3)


def is_id(text) -> bool:
    """Does it look like a `new_id`? Another name says something about a person or a place perhaps."""
    return isinstance(text, str) and re.fullmatch(r"\d{8}T\d{6}-[0-9a-f]{6}", text, re.ASCII) is not None


def new_run(root="runs") -> Path:
    """Make and return `root/<session id>`, a new folder for one visit."""
    p = Path(root) / new_id()
    p.mkdir(parents=True, exist_ok=False)
    return p


def manifest_path(path) -> Path:
    p = Path(path)
    return p.with_name(p.name + ".manifest.json")


def write_manifest(path, kind: str, *, session: str, trial: str | None = None, calibration=None,
                   settings: dict | None = None, started_utc: str | None = None, complete: bool = True,
                   problem: str | None = None, **more) -> Path:
    """Write the manifest of the finished file `path`. kind: "calibration", "position_log", "presses", ...
    calibration: the file it was made with, or its `describe` from before the work. complete=False with `problem`: the
    file ends early. "complete" is about the file only: a latency result is a complete file also if its verdict is to
    film again. more: other parts, e.g. film=describe(film)."""
    if calibration is not None and not isinstance(calibration, dict):
        calibration = describe(calibration)
    text = {"format": FORMAT, "version": VERSION, "kind": kind, "session": session, "trial": trial,
            "file": describe(path), "calibration": calibration, "settings": settings or {}, "started_utc": started_utc,
            "written_utc": utc(), "complete": bool(complete), "problem": problem, **more}
    return write_new(manifest_path(path), to_json(text))


def utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def manifest_of(path) -> dict | None:
    """The manifest of a file, None if it has none. ValueError if it cannot be used, if the file is not the one that it
    was written for, or if there is no such file."""
    m, now = manifest_path(path), _sha(path)
    if not os.path.lexists(m):
        return None
    try:
        text = json.loads(m.read_text(encoding="utf-8"), parse_constant=_no_constant)
        ok = (text["format"], text["version"]) == (FORMAT, VERSION) and _is_file(text["file"]) \
            and (text["calibration"] is None or _is_file(text["calibration"])) and isinstance(text["complete"], bool) \
            and isinstance(text["session"], str) and isinstance(text["kind"], str)
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise ValueError(f"cannot use {m.name}: {type(e).__name__}: {e}") from e
    if not ok:
        raise ValueError(f"cannot use {m.name}: not a {FORMAT} of version {VERSION}")
    if text["file"]["sha256"] != now:
        raise ValueError(f"{Path(path).name} is not the file that {m.name} was written for: changed or exchanged")
    return text


def _sha(path) -> str:
    try:
        return sha256_of(path)
    except OSError as e:
        raise ValueError(f"cannot read {Path(path).name}: {e.strerror or e}") from e


def _no_constant(name):
    raise ValueError(f"{name} is not JSON")


def _is_file(d) -> bool:
    return isinstance(d, dict) and all(isinstance(d.get(k), str) for k in ("name", "sha256")) \
        and isinstance(d.get("bytes"), int) and len(d["sha256"]) == 64 and math.isfinite(d["bytes"])


def calibration_link(log, room) -> tuple[str, str]:
    """Was `log` made with the calibration file `room`? ("verified" | "unverified" | "mismatch", why). ValueError if one
    of the two cannot be read: that says nothing about the other."""
    _sha(log)
    now = _sha(room)
    try:
        m = manifest_of(log)
    except ValueError as e:
        return "mismatch", str(e)
    if m is None:
        return "unverified", f"{Path(log).name} has no manifest: nobody can say which calibration it was made with"
    if m["calibration"] is None:
        return "unverified", f"the manifest of {Path(log).name} names no calibration"
    if m["calibration"]["sha256"] != now:
        return "mismatch", f"{Path(log).name} was made with another calibration than {Path(room).name}"
    return "verified", "the calibration has the SHA-256 that the log's manifest names"
