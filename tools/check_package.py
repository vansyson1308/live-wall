"""Does what a person does who got the installer from somebody else, on a hosted Windows with a second screen (second_screen.py).
Development only, for .github/workflows/studio-package.yml: it installs, moves the mouse, presses keys and pulls the screen's cable.

    python tools/check_package.py LiveWall-Studio-0.9.0-Setup.exe [--mesa FOLDER] [--scaled] [--out FOLDER]

Installs without a question, starts the program by its shortcut, and goes through "Kiểm tra với máy chiếu" with the real mouse and
the real keyboard, looking at the pixels of both screens. Then the same program without a network, a second time, and the
uninstaller. --mesa: OpenGL drawn by the processor, so the window of a graphics card is tried; without it the other window.
No projector, no graphics card and no person is in this: it says that the program works, and nothing about speed.
"""
import argparse
import ctypes
import json
import html
import os
import re
import shutil
import subprocess
import sys
import time
from ctypes import wintypes as w
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
APP = Path(os.environ.get("LOCALAPPDATA", ".")) / "Programs" / "LiveWall Studio"
POWERSHELL = Path(os.environ.get("SYSTEMROOT", "C:/Windows")) / "System32/WindowsPowerShell/v1.0/powershell.exe"
RESULTS = []


def step(what: str, good, said="") -> bool:
    RESULTS.append(bool(good))
    print(f"{'PASS' if good else 'FAIL'}  {what}{'' if good else f'   [{said}]'}", flush=True)
    return bool(good)


def run(*args, seconds=600, **k):
    done = subprocess.run([str(a) for a in args], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=seconds, **k)
    return done.returncode, done.stdout.decode("utf-8", "replace")


class Hand:
    """The mouse and the keyboard, on the program's window."""

    def __init__(self):
        self.user = ctypes.windll.user32
        self.user.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))

    def windows(self) -> dict[str, int]:
        out = {}

        @ctypes.WINFUNCTYPE(w.BOOL, w.HWND, w.LPARAM)
        def one(h, _):
            n = ctypes.create_unicode_buffer(200)
            self.user.GetWindowTextW(h, n, 200)
            if n.value.startswith("LiveWall Studio") and self.user.IsWindowVisible(h):
                out[n.value] = h
            return True
        self.user.EnumWindows(one, 0)
        return out

    def kind(self, h) -> str:
        n = ctypes.create_unicode_buffer(200)
        self.user.GetClassNameW(h, n, 200)
        return n.value

    def wait(self, title="LiveWall Studio", seconds=60, gone=False) -> int:
        end = time.time() + seconds
        while time.time() < end:
            h = self.windows().get(title)
            if bool(h) != gone:
                return h or 1
            time.sleep(0.2)
        return 0

    def box(self, h) -> tuple[int, int, int, int]:
        r, p = w.RECT(), w.POINT(0, 0)
        self.user.GetClientRect(h, ctypes.byref(r))
        self.user.ClientToScreen(h, ctypes.byref(p))
        return p.x, p.y, r.right, r.bottom

    def click(self, h, at, zoom=1.0) -> None:
        x, y, *_ = self.box(h)
        self.user.SetCursorPos(round(x + at[0] * zoom), round(y + at[1] * zoom))
        time.sleep(0.25)
        for flag in (2, 4):
            self.user.mouse_event(flag, 0, 0, 0, 0)
            time.sleep(0.12)
        time.sleep(1.0)                                       # right after a new page or step a click does not count

    def key(self, letter: str) -> None:
        code = ord(letter.upper())
        for flag in (0, 2):
            self.user.keybd_event(code, self.user.MapVirtualKeyW(code, 0), flag, 0)
            time.sleep(0.08)
        time.sleep(0.4)


AUDIT = "{0CCE9226-69AE-11D9-BED3-505054503030}"              # "Filtering Platform Connection", in every language of Windows
ASKED = r"""
$e = Get-WinEvent -FilterHashtable @{LogName='Security'; Id=5154,5155,5156,5157} -ErrorAction SilentlyContinue
"events $($e.Count)"
$e | ? { $_.Message -match 'python(w)?\.exe' -and $_.Message -match 'livewall studio' } | % {
  $x = ([xml]$_.ToXml()).Event.EventData.Data; $get = { param($n) ($x | ? Name -eq $n).'#text' }
  "program $($_.Id) $(& $get 'Direction') $(& $get 'SourceAddress') -> $(& $get 'DestAddress'):$(& $get 'DestPort')" } | Sort-Object -Unique
"names"; Get-DnsClientCache | % Entry | Sort-Object -Unique
"""


def watch_network(on=True) -> None:
    """Windows writes down every connection that any program opens or tries to open."""
    run("wevtutil", "sl", "Security", "/ms:268435456")
    onoff = "enable" if on else "disable"
    code, said = run("auditpol", "/set", f"/subcategory:{AUDIT}", f"/success:{onoff}", f"/failure:{onoff}")
    if code:
        step("Windows writes down connections", False, said)


def drive(a, out: Path) -> None:                              # with the Python of the installed program
    import numpy as np
    from PIL import ImageGrab

    from livewall.studio import check, panel, start, wall
    hand, n = Hand(), [0]
    found = wall.screens()
    step(f"two screens: {found}", len(found) == 2)
    wx, wy, ww, wh = found[1]
    left, top = min(x for x, *_ in found), min(y for _, y, *_ in found)

    def look(name) -> np.ndarray:
        """The wall. Everything is kept as a picture."""
        time.sleep(0.6)
        img = ImageGrab.grab(all_screens=True)
        n[0] += 1
        img.save(out / f"{n[0]:02}-{name}.png")
        return np.asarray(img.convert("RGB"))[wy - top:wy - top + wh, wx - left:wx - left + ww].astype(int)

    class Fake:
        name, gone = "gl", False

        def __init__(self, h):
            _, _, cw, ch = hand.box(h)
            self.zoom = 1.0 if a.cpu else max(min(hand.user.GetDpiForWindow(h) / 96, cw / 1000, ch / 600), 0.2)
            self.size = round(cw / self.zoom), round(ch / self.zoom)

        def poll(self):
            return [], None, []

        def set_tier(self, _):
            pass

        def present(self, *_):
            pass

    def first(h, *commands):
        """Clicks in the first window, by the places that the program itself gives its buttons."""
        fake = Fake(h)
        s = start.Start(fake, screens=lambda: found)
        s.turn(0.0, 0.01)
        for c in commands:
            bx = next((r for r in s.buttons.rects if r[4] == c), None)
            if bx is None:
                step(f"button {c}", False, [r[4] for r in s.buttons.rects])
                return
            hand.click(h, (bx[0] + bx[2] / 2, bx[1] + bx[3] / 2), fake.zoom)
            s.do(c)
            s.turn(0.1, 0.01)

    def task(h, c, command):
        fake = Fake(h)
        _, buttons = panel.draw(panel.layout(*fake.size), panel.View("light", task=c.task()))
        bx = next(r for r in buttons.rects if r[4] == command)
        hand.click(h, (bx[0] + bx[2] / 2, bx[1] + bx[3] / 2), fake.zoom)

    def begin():
        t = time.time()
        os.startfile(Path(os.environ["APPDATA"]) / "Microsoft/Windows/Start Menu/Programs/LiveWall Studio.lnk")
        h = hand.wait()
        step(f"the shortcut opens the first window, {time.time() - t:.1f} s", h)
        time.sleep(5)                                         # what the scenes need is computed behind it
        return hand.wait()                                    # a window without OpenGL 3.3 was given up for another one meanwhile

    h = begin()
    os.startfile(Path(os.environ["APPDATA"]) / "Microsoft/Windows/Start Menu/Programs/LiveWall Studio.lnk")
    time.sleep(6)
    count = int(run(POWERSHELL, "-NoProfile", "-Command", "@(Get-Process pythonw -ErrorAction SilentlyContinue).Count")[1].strip() or 0)
    step("a second click on the shortcut opens no second program", count == 1, count)
    h = hand.wait()
    x, y, cw, ch = hand.box(h)
    step(f"the window lies wholly on the laptop: {x},{y} {cw}x{ch}", cw > 300 and x >= 0 and y >= 0 and x + cw <= found[0][2] + 8 and y + ch <= found[0][3] + 8)
    look("first-window")
    first(h, "screen:1", "check", "speed:none" if a.fast or a.scaled else "speed:quick")
    look("asks-for-the-wall")
    step("nothing covers the other screen before the yes", "LiveWall Studio: tường" not in hand.windows() and "LiveWall Studio: wall" not in hand.windows())
    fake = Fake(h)
    s = start.Start(fake, screens=lambda: found)
    s.turn(0.0, 0.01)
    s.do("screen:1"), s.do("check"), s.do("speed:quick")
    s.turn(0.1, 0.01)
    bx = next(r for r in s.buttons.rects if r[4] == "yes")
    hand.click(h, (bx[0] + bx[2] / 2, bx[1] + bx[3] / 2), fake.zoom)
    end = time.time() + 40
    while not {"LiveWall Studio: tường", "LiveWall Studio: wall"} & set(hand.windows()) and time.time() < end:
        time.sleep(0.2)
    time.sleep(3)
    h = hand.wait()
    img = look("chart")
    s = min(ww / 16, wh / 9)                                  # a projector of another shape keeps black edges
    pw, ph = round(16 * s), round(9 * s)
    pic = img[(wh - ph) // 2:(wh - ph) // 2 + ph, (ww - pw) // 2:(ww - pw) // 2 + pw]
    step("what the picture leaves free is black", img.sum() == pic.sum())
    if a.scaled:
        step(f"the laptop has a scale of 150 % and the wall {ww}x{wh} another one", hand.user.GetDpiForWindow(h) == 144, hand.user.GetDpiForWindow(h))
    corner = [pic[:60, :60], pic[:60, -60:], pic[-60:, :60], pic[-60:, -60:]]
    step("the chart reaches all four corners of the wall", all(c.max() > 200 for c in corner), [int(c.max()) for c in corner])
    said = run("powercfg", "/requests")[1].lower()
    step("Windows is asked to leave the screens on", "pythonw.exe" in said.split("system:")[0], said)
    c = check.Check()
    hands_on = panel.layout(*Fake(h).size).art

    def good():
        task(h, c, "task:good")
        c.answer("ĐẠT")
    good(), good()
    ax, ay, aw, ah = hands_on
    z = Fake(h).zoom
    lx, ly, *_ = hand.box(h)
    at = {}
    for side, part in (("left", 0.25), ("right", 0.75)):
        hand.user.SetCursorPos(round(lx + (ax + aw * part) * z), round(ly + (ay + ah * 0.5) * z))
        time.sleep(4)
        at[side] = look(f"mouse-{side}")
    step("the wall answers the mouse", np.abs(at["left"] - at["right"]).mean() > 0.5, float(np.abs(at["left"] - at["right"]).mean()))
    good()                                                    # follow
    hand.key("b")
    c.answer("ĐẠT")
    img = look("dark")
    step("B makes the wall black", img.max() <= 2, int(img.max()))
    time.sleep(2)
    step("... and it stays black", look("still-dark").max() <= 2)
    good()                                                    # black
    hand.key("b")
    c.answer("ĐẠT")
    step("B again: light", look("light-again").max() > 60)
    hand.key("e")
    time.sleep(4)
    look("question")
    hand.key("s")
    time.sleep(1)
    look("explained")
    for _ in range(6):                                        # more pages than the first question has: what comes after that is no step any more
        hand.key("e")
        time.sleep(1.2)
    c.answer("ĐẠT")
    if a.scaled:                                              # the screen that could be pulled is the laptop's own here
        task(h, c, "task:skip")
        hand.wait("LiveWall Studio: tường", gone=True, seconds=30)
        time.sleep(6)
        look("result-page")
        folder = Path(os.path.expanduser("~/Documents/LiveWall Studio"))
        text = "".join(p.read_text(encoding="utf-8") for p in folder.glob("Ket-qua-*.html"))
        data = json.loads(html.unescape(re.search(r'<pre id="data">(.*?)</pre>', text, re.S)[1])) if text else {"steps": []}
        step("seven steps good, three left out", [s["result"] for s in data["steps"]] == ["ĐẠT"] * 7 + ["BỎ QUA"] * 3, data["steps"])
        h = hand.wait()
        hand.click(h, (ax + aw / 2, ay + 20), z)
        hand.key("q")
        hand.key("q")
        step("Q leaves the program", hand.wait(gone=True, seconds=30))
        return
    run(sys.executable, HERE / "tools" / "second_screen.py", "pull")
    time.sleep(3)
    look("pulled")
    step("the cable is out: no wall's window is left", not {"LiveWall Studio: tường", "LiveWall Studio: wall"} & set(hand.windows()), hand.windows())
    h = hand.wait()
    step("... and the laptop shows the same window, no full picture", h and hand.box(h)[2] <= cw + 20, hand.box(h) if h else "")
    c.answer("ĐẠT")
    good()                                                    # stays
    run(sys.executable, HERE / "tools" / "second_screen.py", "plug")
    time.sleep(4)
    step("plugged in again: the lesson does not come back by itself", not {"LiveWall Studio: tường", "LiveWall Studio: wall"} & set(hand.windows()))
    hand.user.SetForegroundWindow(h)
    hand.click(h, (ax + aw / 2, ay + ah / 2), z)
    hand.key("w")
    time.sleep(2)
    look("wall-again")
    print("measuring, hands off", flush=True)
    folder = Path(os.path.expanduser("~/Documents/LiveWall Studio"))
    end = time.time() + 400
    while not list(folder.glob("Ket-qua-*.html")) and time.time() < end:
        time.sleep(2)
    files = sorted(folder.glob("Ket-qua-*.html"))
    if step("a result file is in the documents", files, [str(p) for p in folder.parent.iterdir()]):
        text = files[-1].read_text(encoding="utf-8")
        shutil.copy(files[-1], out)
        data = json.loads(html.unescape(re.search(r'<pre id="data">(.*?)</pre>', text, re.S)[1]))
        for s in data["steps"]:
            step(f"in the file: {s['title']}", s["result"] == "ĐẠT", s["result"])
        rows = check.rows(data["speed"] or {})
        print(*rows, sep="\n")
        step("the speed of the three lessons is in it", len(rows) == (0 if a.fast else 3), data["speed"] if len(rows) < 3 else "")
        drawn = data["about"]["windows"]
        step(f"drawn by {drawn.get('card') or 'the processor'}", bool(drawn.get("card")) != a.cpu, drawn)
        names = [os.environ.get(k, "") for k in ("USERNAME", "COMPUTERNAME")]
        step("no name of a person or of the computer is in it", not any(x and re.search(rf"\b{re.escape(x)}\b", text, re.I) for x in names))
    h = hand.wait(seconds=30)
    time.sleep(6)
    look("result-page")
    hand.click(h, (ax + aw / 2, ay + 20), z)
    hand.key("q")                                             # from the page with the result to the first page
    hand.key("q")
    step("Q leaves the program", hand.wait(gone=True, seconds=30))
    time.sleep(2)
    h = begin()                                               # a lesson on the laptop alone
    first(h, "scene:field", "begin")
    time.sleep(8)
    look("laptop-only")
    step("a lesson on the laptop leaves the other screen alone", not {"LiveWall Studio: tường", "LiveWall Studio: wall"} & set(hand.windows()))
    h = hand.wait()
    hand.click(h, (ax + aw / 2, ay + ah / 2), z)
    hand.key("q")
    time.sleep(4)
    h = hand.wait(seconds=30)
    step("Q in a lesson goes back to the first window", h)
    hand.click(h, (ax + aw / 2, ay + 20), z)
    hand.key("q")
    step("... and there it leaves", hand.wait(gone=True, seconds=30))
    time.sleep(2)
    h = begin()                                               # hands, on a computer that has no webcam
    first(h, "input:hands", "begin")
    time.sleep(15)
    look("no-webcam")
    h = hand.wait()
    step("without a webcam the lesson is there and says so", h and hand.kind(h) != "#32770", hand.windows())
    hand.click(h, (ax + aw / 2, ay + ah / 2), z)
    hand.key("q")
    time.sleep(6)
    h = hand.wait(seconds=30)
    hand.click(h, (ax + aw / 2, ay + 20), z)
    hand.key("q")
    step("... and is left like the others", hand.wait(gone=True, seconds=30), hand.windows())
    step("the log has no fault in it", logs() and "Traceback" not in logs() and "Fatal" not in logs() and "exception:" not in logs())


def logs() -> str:
    return "\n".join(p.read_text(encoding="utf-8") for p in sorted((Path(os.environ["LOCALAPPDATA"]) / "livewall/studio/logs").glob("*.log")))


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("setup", nargs="?")
    p.add_argument("--mesa")
    p.add_argument("--out", default="package-check")
    p.add_argument("--drive", action="store_true")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--scaled", action="store_true", help="after second_screen.py laptop: two screens with different scales, no cable is pulled")
    p.add_argument("--fast", action="store_true")
    a = p.parse_args()
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    out = Path(a.out).resolve()
    out.mkdir(exist_ok=True)
    if a.drive:
        try:
            drive(a, out)
        finally:
            print("---- log\n" + logs()[-9000:])
        bad = RESULTS.count(False)
        print(f"{len(RESULTS) - bad} of {len(RESULTS)} steps of the program passed")
        return int(bad > 0)
    if os.environ.get("CI") != "true":
        sys.exit("This moves the mouse, installs and pulls a screen. It is for a hosted computer of the CI alone")
    t = time.time()
    code, said = run(a.setup, "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART", f"/LOG={out / 'setup.log'}")
    step(f"installs without a question, {time.time() - t:.0f} s", code == 0 and (APP / "python/pythonw.exe").is_file(), (code, said))
    exe = APP / "python/python.exe"
    bare = {k: v for k, v in os.environ.items() if k.upper() in ("SYSTEMROOT", "WINDIR", "TEMP", "TMP", "LOCALAPPDATA", "APPDATA", "USERPROFILE", "COMSPEC", "HOMEDRIVE",
                                                                 "HOMEPATH", "PROGRAMDATA", "NUMBER_OF_PROCESSORS", "USERNAME", "COMPUTERNAME", "CI")}
    bare["PATH"] = str(Path(os.environ["SYSTEMROOT"]) / "System32")
    bare |= {"HTTPS_PROXY": "http://127.0.0.1:9", "HTTP_PROXY": "http://127.0.0.1:9", "PYTHONPATH": str(out / "nowhere"), "PYTHONHOME": str(out / "nowhere")}
    code, said = run(exe, "-X", "utf8", "-m", "livewall", "studio", "--doctor", env=bare, cwd=out)
    print(said)
    step("the doctor finds everything, without another Python and without a network", code == 0 and "HỎNG" not in said and "chưa tải" not in said and "LƯU Ý" not in said)
    code, said = run(exe, "-X", "utf8", "-m", "livewall", "studio", "--self-test", "--headless", env=bare, cwd=out)
    step("all seven lessons go through", code == 0 and "7/7" in said, said)
    code, said = run(exe, "-X", "utf8", "-c", "from livewall.studio.inputs import camera\nfor k in ('hands', 'pose'): camera._detector(k).close()\nprint('both')", env=bare, cwd=out)
    step("both hand and body models start", code == 0 and "both" in said, said[-1500:])
    if a.mesa:
        for f in Path(a.mesa).glob("*.dll"):
            shutil.copy(f, APP / "python")
        bare["GALLIUM_DRIVER"] = "llvmpipe"                   # the processor, and not Direct3D of a computer that has no graphics card
    code, said = run(exe, "-X", "utf8", "-X", "faulthandler", "-m", "livewall", "studio", "--start", "--seconds", "6", env=bare, cwd=out, seconds=90)
    step("the first window stays open for 6 s and closes by itself", code == 0, (code, said[-3000:]))
    note = Path(os.environ["LOCALAPPDATA"]) / "livewall/studio/opengl-0.9.0.txt"
    step("... and leaves no note of a crash", not note.exists())
    note.write_text("as if the driver had killed it", encoding="utf-8")
    code, said = run(exe, "-X", "utf8", "-m", "livewall", "studio", "--start", "--seconds", "3", env=bare, cwd=out, seconds=90)
    step("after a crash of the driver the processor draws", code == 0 and "the processor draws now" in said, (code, said[-3000:]))
    note.unlink(missing_ok=True)
    cmd = [exe, "-X", "utf8", HERE / "tools" / "check_package.py", "--drive", "--out", out, *([] if a.mesa else ["--cpu"]), *(["--fast"] if a.fast else []), *(["--scaled"] if a.scaled else [])]
    watch_network()
    run(exe, "-c", "import socket; s = socket.socket(); s.settimeout(2); s.connect_ex(('192.0.2.1', 9))", env=bare)                # the watch itself: this one has to be seen
    code, said = run(exe, "-X", "utf8", "-c", "import time, numpy as np\nfrom livewall.studio.inputs import camera\nr = np.random.default_rng(0)\n"
                     "for k in ('hands', 'pose'):\n    d = camera._detector(k)\n    t = time.time()\n    while time.time() < t + 40:\n"
                     "        d(r.integers(0, 255, (360, 640, 3), dtype=np.uint8), time.time())\n    d.close()\nprint('looked')", env=bare, cwd=out)
    step("both models look at pictures for 40 s each", code == 0 and "looked" in said, said[-1500:])
    bad = subprocess.run([str(x) for x in cmd], env=bare, cwd=out, timeout=1500).returncode
    step("the program, by mouse and keyboard", bad == 0)
    watch_network(False)
    code, said = run(POWERSHELL, "-NoProfile", "-Command", ASKED, seconds=300)
    print(said)
    opened = [line for line in said.splitlines() if line.startswith("program")]
    step("the watch sees a connection of the program's Python", any("192.0.2.1:9" in x for x in opened), opened)
    step("... and that one is the only one: lessons, measurement and both models use no network", all("192.0.2.1:9" in x for x in opened), opened)
    folder = Path(os.path.expanduser("~/Documents/LiveWall Studio"))
    kept = len(list(folder.glob("Ket-qua-*.html")))
    run(APP / "unins000.exe", "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART")
    time.sleep(5)
    step("uninstalled, nothing of the program is left", not APP.exists() or not any(APP.rglob("*.*")), [str(p) for p in APP.rglob("*")][:10] if APP.exists() else "")
    step("... and the results are still there", len(list(folder.glob("Ket-qua-*.html"))) == kept)
    bad = RESULTS.count(False)
    print(f"{len(RESULTS) - bad} of {len(RESULTS)} passed. No projector, no graphics card, no person was in this")
    return int(bad > 0)


if __name__ == "__main__":
    sys.exit(main())
