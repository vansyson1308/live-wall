"""Files that a visit cannot make again: written whole or not at all, and never over another file. Agent-owned.

    refuse_taken(path)            before a device opens: is there something with this name already?
    write_new(path, data)         a finished result under a new name
    checkpoint(path, data)        a file that is rewritten while work goes on (never a finished result)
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

import errno
import hashlib
import json
import math
import os
import secrets
import time
from pathlib import Path

FORMAT, VERSION = "livewall.manifest", 1
_NO_LINKS = {errno.EPERM, errno.EACCES, errno.ENOSYS, errno.EXDEV, errno.EINVAL, errno.EMLINK,
             getattr(errno, "EOPNOTSUPP", errno.ENOSYS), getattr(errno, "ENOTSUP", errno.ENOSYS)}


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
    """Write text or bytes to a new file. OSError if the disk refuses: nothing is left under the name then. Taken if the
    name is in use, or was taken in the meantime: the message then says where the result was kept."""
    p = refuse_taken(path)
    part = _part(p, data)
    try:
        _publish(part, p)
    except FileExistsError:
        kept = p.with_name(f"{p.stem}.kept-{secrets.token_hex(3)}{p.suffix}")
        os.replace(part, kept)
        raise Taken(f"{p} appeared while the work went on and is not overwritten. This result is in {kept}") from None
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    return p


def checkpoint(path, data) -> Path:
    """Replace the file as a whole: a reader, or a crash, finds the old state or the new one. Never for a result, and never
    through a link."""
    p = Path(path)
    if p.is_symlink():
        raise Taken(f"{p} is a link and is not written through")
    os.replace(_part(p, data), p)
    return p


def _part(p: Path, data) -> Path:
    """`data` on the disk under a passing name in the same folder."""
    part = p.with_name(f".{p.name}.{secrets.token_hex(4)}.part")
    try:
        with open(part, "xb") as f:
            f.write(data.encode("utf-8") if isinstance(data, str) else data)
            f.flush()
            os.fsync(f.fileno())
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    return part


def _publish(part: Path, p: Path) -> None:
    """Give `part` the name `p`. FileExistsError if it is taken, also since a moment ago."""
    if os.name == "nt":
        os.rename(part, p)                                    # refuses to replace, unlike everywhere else
        return
    try:
        os.link(part, p)
    except OSError as e:
        if e.errno not in _NO_LINKS:                          # EEXIST is one of these: it goes to the caller
            raise
        _copy_new(part, p)                                    # a USB stick: FAT has no hard links
    try:
        part.unlink()
    except OSError:                                           # the result has its name: a second one does no harm
        pass


def _copy_new(part: Path, p: Path) -> None:
    with open(p, "xb") as f:
        try:
            f.write(part.read_bytes())
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            p.unlink(missing_ok=True)                         # ours: "xb" has just made it
            raise


def to_json(x) -> str:
    """JSON text of numbers, texts, lists and dicts. ValueError for NaN and infinity: JSON has none."""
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
    file ends early. more: other parts, e.g. film=describe(film)."""
    if calibration is not None and not isinstance(calibration, dict):
        calibration = describe(calibration)
    text = {"format": FORMAT, "version": VERSION, "kind": kind, "session": session, "trial": trial,
            "file": describe(path), "calibration": calibration, "settings": settings or {}, "started_utc": started_utc,
            "written_utc": utc(), "complete": bool(complete), "problem": problem, **more}
    return write_new(manifest_path(path), to_json(text))


def utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def manifest_of(path) -> dict | None:
    """The manifest of a file, None if it has none. ValueError if it cannot be used, or if the file is not the one that
    it was written for."""
    m = manifest_path(path)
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
    if text["file"]["sha256"] != sha256_of(path):
        raise ValueError(f"{Path(path).name} is not the file that {m.name} was written for: it was changed or exchanged")
    return text


def _no_constant(name):
    raise ValueError(f"{name} is not JSON")


def _is_file(d) -> bool:
    return isinstance(d, dict) and all(isinstance(d.get(k), str) for k in ("name", "sha256")) \
        and isinstance(d.get("bytes"), int) and len(d["sha256"]) == 64 and math.isfinite(d["bytes"])


def calibration_link(log, room) -> tuple[str, str]:
    """Was `log` made with the calibration file `room`? ("verified" | "unverified" | "mismatch", why)."""
    try:
        m = manifest_of(log)
    except ValueError as e:
        return "mismatch", str(e)
    if m is None:
        return "unverified", f"{Path(log).name} has no manifest: nobody can say which calibration it was made with"
    if m["calibration"] is None:
        return "unverified", f"the manifest of {Path(log).name} names no calibration"
    if m["calibration"]["sha256"] != sha256_of(room):
        return "mismatch", f"{Path(log).name} was made with another calibration than {Path(room).name}"
    return "verified", "the calibration has the SHA-256 that the log's manifest names"
