"""Phase 1: connect to the Android game and show a low-latency live feed."""

from __future__ import annotations

import argparse
import ctypes
import os
import shutil
import subprocess
import sys
import time
from ctypes import wintypes
from pathlib import Path

import cv2
import mss
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
NO_CONSOLE = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
from .main_config import load_config


def resolve_tool(name: str, configured: str = "") -> str:
    """Find a working executable, skipping stale/non-executable PATH entries."""
    candidates: list[Path] = []
    if configured:
        candidate = Path(configured)
        candidates.append(candidate if candidate.is_absolute() else ROOT / candidate)
    bundled = {
        "adb": ROOT / "tools" / "platform-tools" / "adb.exe",
        "scrcpy": ROOT / "tools" / "scrcpy" / "scrcpy.exe",
    }.get(name.lower())
    if bundled:
        candidates.append(bundled)
    for entry in os.environ.get("PATH", "").split(os.pathsep):
        if entry:
            candidates.append(Path(entry) / (name + ".exe"))
    for candidate in candidates:
        if candidate.is_file() and candidate.stat().st_size > 0:
            return str(candidate.resolve())
    found = shutil.which(name)
    if found and Path(found).is_file() and Path(found).stat().st_size:
        return str(Path(found).resolve())
    raise FileNotFoundError(f"Could not find a working {name}.exe. Set its path in config.json.")


def run_checked(args: list[str], timeout: float = 15) -> str:
    result = subprocess.run(args, capture_output=True, text=True, timeout=timeout,
                            creationflags=NO_CONSOLE)
    if result.returncode:
        message = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(f"Command failed ({result.returncode}): {' '.join(args)}\n{message}")
    return result.stdout.strip()


def check_device(adb: str, preferred_serial: str = "") -> str:
    devices = run_checked([adb, "devices", "-l"])
    online = [
        parts[0]
        for line in devices.splitlines()[1:]
        if len(parts := line.split()) >= 2 and parts[1] == "device"
    ]
    if not online:
        raise RuntimeError("No authorized Android device found. Connect and unlock the phone or tablet, then accept its USB debugging prompt.")
    preferred_serial = (preferred_serial or "").strip()
    if preferred_serial:
        if preferred_serial not in online:
            raise RuntimeError(
                f"Configured Android device {preferred_serial!r} is not authorized. "
                f"Authorized devices: {', '.join(online)}"
            )
        return preferred_serial
    if len(online) > 1:
        raise RuntimeError(
            f"More than one Android device is connected: {', '.join(online)}. "
            "Set device_serial in config.json or in the dashboard's Android game device field."
        )
    return online[0]


def launch_game(adb: str, package: str, serial: str = "") -> None:
    target = [adb, "-s", serial] if serial else [adb]
    activity = run_checked([*target, "shell", "cmd", "package", "resolve-activity", "--brief", package])
    component = next((line.strip() for line in activity.splitlines() if line.strip().startswith(package + "/")), None)
    if not component:
        raise RuntimeError(f"Could not resolve a launch activity for {package}: {activity}")
    run_checked([*target, "shell", "am", "start", "-n", component])


def window_handle(title: str) -> int | None:
    """Return the first visible top-level Windows window with this exact title."""
    user32 = ctypes.windll.user32
    found: list[int] = []
    enum_proc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    @enum_proc
    def callback(hwnd: int, _lparam: int) -> bool:
        length = user32.GetWindowTextLengthW(hwnd)
        if length:
            buffer = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, buffer, length + 1)
            if buffer.value == title and user32.IsWindowVisible(hwnd):
                found.append(hwnd)
        return True

    user32.EnumWindows(callback, 0)
    return found[0] if found else None


def point_over_window(hwnd: int | None, x: int, y: int) -> bool:
    """True when the top-level window at screen point (x, y) is ``hwnd``.

    MSS reads composed desktop pixels, so an occluded scrcpy window silently
    returns another application's window and the perception layer sees a
    non-game screen. This check makes that failure explicit.
    """
    if not hwnd:
        return False
    user32 = ctypes.windll.user32
    user32.WindowFromPoint.restype = wintypes.HWND
    user32.WindowFromPoint.argtypes = [wintypes.POINT]
    user32.GetAncestor.restype = wintypes.HWND
    user32.GetAncestor.argtypes = [wintypes.HWND, ctypes.c_uint]
    under = user32.WindowFromPoint(wintypes.POINT(int(x), int(y)))
    if not under:
        return False
    root = user32.GetAncestor(under, 2)  # GA_ROOT
    return int(root or 0) == int(hwnd)


def window_client_rect(title: str) -> dict | None:
    """Return the client area of a top-level Windows window by exact title."""
    user32 = ctypes.windll.user32
    hwnd = window_handle(title)
    if hwnd is None:
        return None
    rect = wintypes.RECT()
    if not user32.GetClientRect(hwnd, ctypes.byref(rect)):
        return None
    origin = wintypes.POINT(0, 0)
    if not user32.ClientToScreen(hwnd, ctypes.byref(origin)):
        return None
    width, height = rect.right - rect.left, rect.bottom - rect.top
    if width <= 0 or height <= 0:
        return None
    return {"left": origin.x, "top": origin.y, "width": width, "height": height}


def run() -> int:
    parser = argparse.ArgumentParser(description="Show an Android phone or tablet screen in a live Windows desktop feed.")
    parser.add_argument("--no-launch", action="store_true", help="Do not launch/re-focus the game before connecting.")
    args = parser.parse_args()
    config = load_config()
    adb = resolve_tool("adb", config.get("adb_path", ""))
    scrcpy = resolve_tool("scrcpy", config.get("scrcpy_path", ""))

    print(f"ADB: {run_checked([adb, 'version']).splitlines()[0]}")
    print(f"scrcpy: {run_checked([scrcpy, '--version']).splitlines()[0]}")
    serial = check_device(adb, config.get("device_serial", ""))
    print(f"Connected device: {serial}")
    size = run_checked([adb, "-s", serial, "shell", "wm", "size"])
    print(f"Device display: {size}")
    if not args.no_launch:
        launch_game(adb, config["package_name"], serial)
        print("Game launch activity started.")

    title = config["scrcpy_window_title"]
    mirror_args = [
        scrcpy, "--window-title", title,
        "--max-size", str(config["max_size"]),
        "--max-fps", str(config["max_fps"]),
        "--no-audio", "--stay-awake",
    ]
    if serial:
        mirror_args += ["--serial", serial]
    mirror = subprocess.Popen(mirror_args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                              creationflags=NO_CONSOLE)
    print("Starting live feed. Press Q or Esc in the feed window to stop.")

    title_bar = "Play2Win Phase 1 | Live phone feed | Q/Esc to close"
    cv2.namedWindow(title_bar, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(title_bar, 540, 960)
    frames = 0
    frame_times: list[float] = []
    last_status = time.perf_counter()
    try:
        with mss.MSS() as capture:
            while mirror.poll() is None:
                rect = window_client_rect(title)
                if rect is None:
                    cv2.waitKey(int(config["capture_poll_ms"]))
                    continue
                start = time.perf_counter()
                raw = np.asarray(capture.grab(rect))
                frame = cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)
                frames += 1
                frame_times.append(time.perf_counter() - start)
                if len(frame_times) > 120:
                    frame_times.pop(0)
                if time.perf_counter() - last_status >= 2:
                    elapsed = time.perf_counter() - last_status
                    fps = frames / elapsed
                    avg_ms = 1000 * sum(frame_times) / max(1, len(frame_times))
                    cv2.setWindowTitle(title_bar, f"Play2Win Phase 1 | {fps:.1f} FPS | capture {avg_ms:.1f} ms | Q/Esc to close")
                    frames = 0
                    last_status = time.perf_counter()
                cv2.imshow(title_bar, frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    return 0
    except KeyboardInterrupt:
        return 0
    finally:
        cv2.destroyAllWindows()
        if mirror.poll() is None:
            mirror.terminate()
            try:
                mirror.wait(timeout=5)
            except subprocess.TimeoutExpired:
                mirror.kill()
        print("Live feed stopped.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(run())
    except (FileNotFoundError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"Phase 1 error: {exc}", file=sys.stderr)
        raise SystemExit(1)
