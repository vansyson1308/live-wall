"""A second screen for a hosted Windows that has one: what the Studio does with a projector, a pulled cable, a scale of 150 %.
Development only, for .github/workflows/studio-package.yml. Never run it on a computer that somebody uses: it installs a driver.

    python tools/second_screen.py install FOLDER      FOLDER: the unpacked Virtual Display Driver (x64, "Driver Only")
    python tools/second_screen.py pull | plug         the cable
    python tools/second_screen.py laptop              the virtual screen is the laptop's, at a scale of 150 %
    python tools/second_screen.py show                every screen that Windows has

It is no projector: no light, no delay, no graphics card.
"""
import ctypes
import os
import re
import subprocess
import sys
import time
from ctypes import wintypes as w
from pathlib import Path

HARDWARE = "Root\\MttVDD"
DISPLAY = "{4d36e968-e325-11ce-bfc1-08002be10318}"
SETTINGS = Path("C:/VirtualDisplayDriver/vdd_settings.xml")


class Guid(ctypes.Structure):
    _fields_ = [("a", w.DWORD), ("b", w.WORD), ("c", w.WORD), ("d", ctypes.c_ubyte * 8)]


class Info(ctypes.Structure):
    _fields_ = [("size", w.DWORD), ("guid", Guid), ("inst", w.DWORD), ("reserved", ctypes.c_void_p)]


def _device(inf: Path) -> None:
    """What `devcon install` does: a device that no bus reports, and its driver."""
    setup, newdev, ole = ctypes.WinDLL("setupapi", use_last_error=True), ctypes.WinDLL("newdev", use_last_error=True), ctypes.OleDLL("ole32")
    guid = Guid()
    ole.CLSIDFromString(DISPLAY, ctypes.byref(guid))

    def good(answer, what):
        if not answer or answer == ctypes.c_void_p(-1).value:
            raise OSError(f"{what}: {ctypes.WinError(ctypes.get_last_error())}")
        return answer
    setup.SetupDiCreateDeviceInfoList.restype = ctypes.c_void_p
    many = ctypes.c_void_p(good(setup.SetupDiCreateDeviceInfoList(ctypes.byref(guid), None), "list"))
    one = Info(size=ctypes.sizeof(Info))
    good(setup.SetupDiCreateDeviceInfoW(many, "Display", ctypes.byref(guid), None, None, 1, ctypes.byref(one)), "device")
    name = ctypes.create_unicode_buffer(HARDWARE + "\0")
    good(setup.SetupDiSetDeviceRegistryPropertyW(many, ctypes.byref(one), 1, name, ctypes.sizeof(name)), "hardware id")
    good(setup.SetupDiCallClassInstaller(0x19, many, ctypes.byref(one)), "register")
    again = w.BOOL(False)
    good(newdev.UpdateDriverForPlugAndPlayDevicesW(None, HARDWARE, str(inf), 1, ctypes.byref(again)), "driver")


def _ids() -> list[str]:
    said = subprocess.run(["pnputil", "/enum-devices", "/class", "Display"], capture_output=True, text=True, errors="replace").stdout
    return re.findall(r"ROOT\\DISPLAY\\\d+", said, re.I)


class Mode(ctypes.Structure):
    _fields_ = [("name", ctypes.c_wchar * 32), ("v", w.WORD * 4), ("fields", w.DWORD), ("x", w.LONG), ("y", w.LONG), ("turn", w.DWORD), ("fixed", w.DWORD),
                ("s", ctypes.c_short * 5), ("form", ctypes.c_wchar * 32), ("log", w.WORD), ("bits", w.DWORD), ("wide", w.DWORD), ("high", w.DWORD),
                ("flags", w.DWORD), ("hertz", w.DWORD), ("rest", w.DWORD * 8)]


class Device(ctypes.Structure):
    _fields_ = [("cb", w.DWORD), ("name", ctypes.c_wchar * 32), ("text", ctypes.c_wchar * 128), ("state", w.DWORD), ("id", ctypes.c_wchar * 128), ("key", ctypes.c_wchar * 128)]


def _mode(name: str) -> Mode:
    m = Mode()
    m.v[2] = ctypes.sizeof(Mode)
    ctypes.windll.user32.EnumDisplaySettingsW(name, -1, ctypes.byref(m))
    return m


def screens() -> list:
    user, out, i = ctypes.windll.user32, [], 0
    d = Device(cb=ctypes.sizeof(Device))
    while user.EnumDisplayDevicesW(None, i, ctypes.byref(d), 0):
        i += 1
        if d.state & 1:
            m = _mode(d.name)
            out.append((d.name, d.text, m.wide, m.high, m.hertz, m.x, m.y))
    return out


SCALES = (100, 125, 150, 175, 200, 225, 250, 300, 350, 400, 450, 500)


def scale(name: str, percent: int) -> int:
    """What Settings, Display, Scale does, at once and without signing out. Gives back what it is then."""
    import struct
    user = ctypes.windll.user32
    n, m = w.UINT(), w.UINT()
    user.GetDisplayConfigBufferSizes(2, ctypes.byref(n), ctypes.byref(m))
    paths, modes = (ctypes.c_ubyte * (72 * n.value))(), (ctypes.c_ubyte * (64 * m.value))()
    user.QueryDisplayConfig(2, ctypes.byref(n), paths, ctypes.byref(m), modes, None)
    for i in range(n.value):
        adapter, source = bytes(paths[72 * i:72 * i + 8]), struct.unpack("<I", bytes(paths[72 * i + 8:72 * i + 12]))[0]

        def ask(kind: int, rest: int, call, last=b""):
            b = ctypes.create_string_buffer(struct.pack("<iI8sI", kind, 20 + rest, adapter, source) + last.ljust(rest, b"\0"), 20 + rest)
            if answer := call(b):
                raise OSError(f"display config {kind}: {answer}")
            return b.raw[20:]
        if ask(1, 64, user.DisplayConfigGetDeviceInfo).decode("utf-16-le").split("\0")[0] != name:
            continue
        least, _, most = struct.unpack("<3i", ask(-3, 12, user.DisplayConfigGetDeviceInfo))
        ask(-4, 4, user.DisplayConfigSetDeviceInfo, struct.pack("<i", min(SCALES.index(percent) + least, most)))
        time.sleep(2)
        least, now, _ = struct.unpack("<3i", ask(-3, 12, user.DisplayConfigGetDeviceInfo))
        return SCALES[now - least]
    raise OSError(f"no screen {name}")


def laptop() -> int:
    """The virtual screen becomes the laptop's: 1920 x 1080 at 150 %, as most laptops are. The old one is the projector then, at
    100 % and 4:3. True scales differ between the two, which is where windows come out too big, too small or beside the screen."""
    user = ctypes.windll.user32
    new = next(x for x in screens() if "Virtual" in x[1])
    old = next(x for x in screens() if x is not new and x[0] != new[0])
    for (name, _, wide, *_), x, flags in ((new, 0, 0x10000011), (old, new[2], 0x10000001)):          # NORESET, UPDATEREGISTRY, for one of them SET_PRIMARY
        m = _mode(name)
        m.fields, m.x, m.y = 0x20, x, 0                                                             # the place alone
        user.ChangeDisplaySettingsExW(name, ctypes.byref(m), None, flags, None)
    user.ChangeDisplaySettingsExW(None, None, None, 0, None)
    time.sleep(3)
    got = scale(new[0], 150)
    print(*screens(), f"scale of the laptop: {got} %", sep="\n")
    return 0 if got == 150 and next(x for x in screens() if x[0] == new[0])[5:] == (0, 0) else 1


def wait(n: int, seconds: float = 30) -> bool:
    end = time.time() + seconds
    while len(screens()) != n and time.time() < end:
        time.sleep(0.5)
    print(*screens(), sep="\n", flush=True)
    return len(screens()) == n


def main() -> int:
    what = sys.argv[1]
    if what == "install":
        if os.environ.get("CI") != "true":
            sys.exit("This installs a driver. It is for a hosted computer of the CI alone")
        folder = Path(sys.argv[2])
        inf = next(folder.rglob("*.inf"))
        given = next(folder.rglob("vdd_settings.xml"), None)
        if given:
            SETTINGS.parent.mkdir(exist_ok=True)
            SETTINGS.write_bytes(given.read_bytes())
        _device(inf.resolve())
        subprocess.run(["DisplaySwitch.exe", "/extend"])
        return 0 if wait(2) else 1
    if what in ("pull", "plug"):
        for i in _ids():
            subprocess.run(["pnputil", "/disable-device" if what == "pull" else "/enable-device", i], check=True)
        if what == "plug":
            time.sleep(2)
            subprocess.run(["DisplaySwitch.exe", "/extend"])
        return 0 if wait(1 if what == "pull" else 2) else 1
    if what == "laptop":
        return laptop()
    print(*screens(), sep="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
