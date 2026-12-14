"""Capture the scrcpy window directly through Windows Graphics Capture.

The mirror is kept off-screen and captured by HWND, so automation never scans
the desktop and the user can work in other Windows applications while the
phone continues running.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes
import queue
import subprocess
import threading
import time

import numpy as np
from windows_capture import WindowsCapture

from .phase_one_live_feed import NO_CONSOLE, resolve_tool, window_handle


class ScrcpyCapture:
    def __init__(self, config: dict, device, log=None):
        self.config = config
        self.android_device = device
        self.log = log or (lambda *_: None)
        self.proc: subprocess.Popen | None = None
        self.frames: queue.Queue = queue.Queue(maxsize=1)
        self._stop = False
        self._last_error: str | None = None
        self.title = config.get("scrcpy_window_title", "Play2Win Live Feed")
        self.rect: dict[str, int] | None = None
        self.hwnd: int | None = None
        self.client_size: tuple[int, int] | None = None
        self._wgc: WindowsCapture | None = None
        self._wgc_control = None
        self._lifecycle_lock = threading.RLock()
        self.screen_off = bool(config.get("turn_screen_off", False))

    def on_frame_arrived(self, frame, control) -> None:
        if self._stop:
            return
        try:
            # The WGC frame is BGRA; OpenCV consumes BGR. Copy because the
            # native frame buffer is reused as soon as the callback returns.
            image = frame.frame_buffer[:, :, :3].copy(order="C")
            if self.client_size:
                client_w, client_h = self.client_size
                frame_h, frame_w = image.shape[:2]
                extra_w, extra_h = frame_w - client_w, frame_h - client_h
                # WGC can return the HWND's non-client title bar and resize
                # borders along with the scrcpy client. Those pixels shift all
                # CV coordinates. Crop only when the deltas are small and the
                # complete client area is present; otherwise preserve the
                # frame and report its observed dimensions unchanged.
                if (0 <= extra_w <= 16 and
                        0 <= extra_h <= max(80, int(frame_h * 0.08))):
                    left = extra_w // 2
                    top = extra_h
                    image = image[top:top + client_h, left:left + client_w]
            item = (image, time.perf_counter())
            try:
                self.frames.put_nowait(item)
            except queue.Full:
                try:
                    self.frames.get_nowait()
                except queue.Empty:
                    pass
                try:
                    self.frames.put_nowait(item)
                except queue.Full:
                    pass
            frame_h, frame_w = image.shape[:2]
            self.rect = {"left": 0, "top": 0, "width": int(frame_w), "height": int(frame_h)}
            self._last_error = None
        except Exception as exc:
            self._last_error = f"Windows window capture failed: {exc}"
            self.log("%s", self._last_error)

    def on_closed(self) -> None:
        if not self._stop:
            self._last_error = "scrcpy capture window closed"
            self.log("%s", self._last_error)

    def start(self):
        with self._lifecycle_lock:
            return self._start_unlocked()

    def _start_unlocked(self):
        if self.proc and self.proc.poll() is None:
            return
        scrcpy = resolve_tool("scrcpy", self.config.get("scrcpy_path", ""))
        x = int(self.config.get("capture_offscreen_x", 5000))
        y = int(self.config.get("capture_offscreen_y", 5000))
        args = [scrcpy, "--window-title", self.title, "--max-size",
                str(self.config.get("max_size", 1080)), "--max-fps",
                str(self.config.get("max_fps", 60)), "--no-audio",
                "--window-x", str(x), "--window-y", str(y)]
        if self.screen_off:
            args.append("--turn-screen-off")
        else:
            args.append("--stay-awake")
        if self.android_device.serial:
            args += ["--serial", self.android_device.serial]
        self._stop = False
        self.proc = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                     creationflags=NO_CONSOLE)
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"scrcpy exited with code {self.proc.returncode}")
            self.hwnd = window_handle(self.title)
            if self.hwnd:
                break
            time.sleep(.05)
        if not self.hwnd:
            self.close()
            raise TimeoutError("scrcpy window handle did not appear")

        client = ctypes.wintypes.RECT()
        user32 = ctypes.windll.user32
        if user32.GetClientRect(ctypes.c_void_p(self.hwnd), ctypes.byref(client)):
            self.client_size = (int(client.right - client.left), int(client.bottom - client.top))
        else:
            self.client_size = None

        # Ensure it remains safely outside the desktop even if scrcpy ignores
        # the initial coordinates on this Windows build.
        user32.SetWindowPos.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                                        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint]
        user32.SetWindowPos(ctypes.c_void_p(self.hwnd), None, x, y, 0, 0,
                            0x0001 | 0x0004 | 0x0010)  # NOSIZE | NOZORDER | NOACTIVATE

        self._wgc = WindowsCapture(cursor_capture=False, draw_border=False,
                                   dirty_region=False, window_hwnd=int(self.hwnd))
        self._wgc.event(self.on_frame_arrived)
        self._wgc.event(self.on_closed)
        self._wgc_control = self._wgc.start_free_threaded()
        try:
            first = self.frames.get(timeout=10)
        except queue.Empty as exc:
            detail = f": {self._last_error}" if self._last_error else ""
            self.close()
            raise TimeoutError(f"Windows Graphics Capture produced no phone frame{detail}") from exc
        try:
            self.frames.put_nowait(first)
        except queue.Full:
            pass
        self.log("scrcpy video captured off-screen via Windows Graphics Capture (%dx%d); desktop is unobstructed%s",
                 self.rect["width"], self.rect["height"],
                 "; phone display is off with -S while the mirror remains live" if self.screen_off else "")

    def read(self):
        with self._lifecycle_lock:
            if not self.proc or self.proc.poll() is not None:
                raise RuntimeError("scrcpy stream is not running")
            try:
                return self.frames.get(timeout=1.0)
            except queue.Empty as exc:
                detail = f": {self._last_error}" if self._last_error else ""
                raise TimeoutError(f"No fresh phone frame arrived within 1 second{detail}") from exc

    def set_screen_off(self, enabled: bool):
        """Restart only the scrcpy mirror with -S; the game and ADB stay alive."""
        with self._lifecycle_lock:
            enabled = bool(enabled)
            self.screen_off = enabled
            self.config["turn_screen_off"] = enabled
            self._close_unlocked()
            while True:
                try:
                    self.frames.get_nowait()
                except queue.Empty:
                    break
            self._start_unlocked()
            return enabled

    def close(self):
        with self._lifecycle_lock:
            self._close_unlocked()

    def _close_unlocked(self):
        self._stop = True
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=2)
        self.proc = None
        if self._wgc_control is not None:
            try:
                self._wgc_control.wait()
            except Exception as exc:
                self.log("Windows Graphics Capture closed with a warning: %s", exc)
        self._wgc_control = None
        self._wgc = None
        self.hwnd = None
        self.rect = None
