"""A second screen for a hosted Windows that has one: what the Studio does with a projector, a pulled cable, a scale of 150 %.
Development only, for .github/workflows/studio-package.yml. Never run it on a computer that somebody uses: it installs a driver.

    python tools/second_screen.py install FOLDER      FOLDER: the unpacked Virtual Display Driver (x64, "Driver Only")
    python tools/second_screen.py pull | plug         the cable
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


def screens() -> list:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    class Mode(ctypes.Structure):
        _fields_ = [("name", ctypes.c_wchar * 32), ("v", w.WORD * 4), ("fields", w.DWORD), ("x", w.LONG), ("y", w.LONG), ("turn", w.DWORD), ("fixed", w.DWORD),
                    ("s", ctypes.c_short * 5), ("form", ctypes.c_wchar * 32), ("log", w.WORD), ("bits", w.DWORD), ("wide", w.DWORD), ("high", w.DWORD),
                    ("flags", w.DWORD), ("hertz", w.DWORD), ("rest", w.DWORD * 8)]

    class Device(ctypes.Structure):
        _fields_ = [("cb", w.DWORD), ("name", ctypes.c_wchar * 32), ("text", ctypes.c_wchar * 128), ("state", w.DWORD), ("id", ctypes.c_wchar * 128), ("key", ctypes.c_wchar * 128)]
    user, out, i = ctypes.windll.user32, [], 0
    d = Device(cb=ctypes.sizeof(Device))
    while user.EnumDisplayDevicesW(None, i, ctypes.byref(d), 0):
        i += 1
        if d.state & 1:
            m = Mode()
            m.v[2] = ctypes.sizeof(Mode)
            user.EnumDisplaySettingsW(d.name, -1, ctypes.byref(m))
            out.append((d.name, d.text, m.wide, m.high, m.hertz, m.x, m.y))
    return out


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
    print(*screens(), sep="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
