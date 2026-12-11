"""Low-latency local frame capture from the scrcpy window (preserves Phase 1)."""

from __future__ import annotations

import ctypes
import subprocess
import queue
import threading
import time

import cv2
import mss
import numpy as np

from .phase1 import NO_CONSOLE, point_over_window, resolve_tool, window_client_rect, window_handle

HWND_TOPMOST = -1
SWP_NOMOVE = 0x0002
SWP_NOSIZE = 0x0001
SWP_NOACTIVATE = 0x0010


class ScrcpyCapture:
    def __init__(self, config: dict, device, log=None):
        self.config = config
        self.device = device
        self.log = log or (lambda *_: None)
        self.proc = None
        self.capture = None
        self.frames = queue.Queue(maxsize=1)
        self._stop = threading.Event()
        self._thread = None
        self._last_error = None
        self._last_rect_refresh = 0.0
        self.title = config.get("scrcpy_window_title", "Play2Win Live Feed")
        self.rect = None
        self.hwnd = None
        self._occluded = 0
        self._warned = False

    def start(self):
        scrcpy = resolve_tool("scrcpy", self.config.get("scrcpy_path", ""))
        args = [scrcpy, "--window-title", self.title, "--max-size", str(self.config.get("max_size", 1080)),
                "--max-fps", str(self.config.get("max_fps", 60)), "--no-audio", "--stay-awake",
                # The capture reads composed desktop pixels. Without this the feed
                # can be silently covered by any other window, and vision then sees
                # that window instead of the phone.
                "--always-on-top"]
        screen_width = ctypes.windll.user32.GetSystemMetrics(0)
        desired_x = int(self.config.get("scrcpy_window_x", max(0, screen_width - 500)))
        args += ["--window-x", str(desired_x), "--window-y", str(self.config.get("scrcpy_window_y", 0))]
        if self.device.serial:
            args += ["--serial", self.device.serial]
        self.proc = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                     creationflags=NO_CONSOLE)
        self.capture = mss.MSS()
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"scrcpy exited with code {self.proc.returncode}")
            self.hwnd = window_handle(self.title)
            self.rect = window_client_rect(self.title)
            if self.rect:
                self._ensure_visible()
                self._stop.clear()
                self._thread = threading.Thread(target=self._capture_loop, name="play2win-screen-capture", daemon=True)
                self._thread.start()
                self.log(f"scrcpy feed ready ({self.rect['width']}x{self.rect['height']})")
                return
            time.sleep(0.1)
        raise TimeoutError("scrcpy window did not appear within 15 seconds")

    def _ensure_visible(self) -> None:
        """Re-assert topmost placement; the window is the only frame source."""
        if not self.hwnd or not self.rect:
            return
        user32 = ctypes.windll.user32
        user32.SetWindowPos.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                                        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint]
        user32.SetWindowPos(ctypes.c_void_p(self.hwnd), ctypes.c_void_p(HWND_TOPMOST), 0, 0, 0, 0,
                            SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE)

    def _covered(self) -> bool:
        if not self.rect:
            return True
        if not self.hwnd:
            self.hwnd = window_handle(self.title)
        if not self.hwnd:
            return True
        cx = self.rect["left"] + self.rect["width"] // 2
        cy = self.rect["top"] + self.rect["height"] // 2
        return not point_over_window(self.hwnd, cx, cy)

    def read(self):
        if not self.proc or self.proc.poll() is not None:
            raise RuntimeError("scrcpy stream is not running")
        try:
            return self.frames.get(timeout=1.0)
        except queue.Empty:
            detail=f": {self._last_error}" if self._last_error else ""
            raise TimeoutError(f"No fresh scrcpy frame arrived within 1 second{detail}")

    def _capture_loop(self):
        """Capture continuously so MSS and perception overlap instead of serializing."""
        try:
            # MSS instances should be created and consumed on the same thread.
            with mss.MSS() as capture:
                self.capture=capture
                while not self._stop.is_set() and self.proc and self.proc.poll() is None:
                    now=time.monotonic()
                    if now-self._last_rect_refresh>=.5:
                        self.rect=window_client_rect(self.title) or self.rect
                        self._last_rect_refresh=now
                    if not self.rect:
                        self._last_error="scrcpy window is unavailable"
                        self._stop.wait(.02)
                        continue
                    if self._covered():
                        self._ensure_visible()
                        if self._covered():
                            self._occluded+=1
                            self._last_error="scrcpy window is covered by another window"
                            self._stop.wait(.01)
                            continue
                    self._occluded=0
                    raw=np.asarray(capture.grab(self.rect))
                    item=(cv2.cvtColor(raw,cv2.COLOR_BGRA2BGR),time.perf_counter())
                    self._last_error=None
                    try:self.frames.put_nowait(item)
                    except queue.Full:
                        try:self.frames.get_nowait()
                        except queue.Empty:pass
                        try:self.frames.put_nowait(item)
                        except queue.Full:pass
        except Exception as exc:
            self._last_error=str(exc)

    def close(self):
        self._stop.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2)
        self._thread=None
        if self.capture:
            self.capture = None
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None
        self.hwnd = None
