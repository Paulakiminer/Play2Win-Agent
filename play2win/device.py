"""ADB connectivity, lifecycle, and touch input for the selected Android device."""

from __future__ import annotations

import re
import subprocess
import threading
import time
from dataclasses import dataclass

from .phase1 import NO_CONSOLE, check_device, resolve_tool, run_checked


@dataclass
class DeviceInfo:
    serial: str
    model: str
    resolution: tuple[int, int]
    density: int


class DeviceLockedError(RuntimeError):
    """The display is awake but Android still requires the user to unlock it."""


class AndroidDevice:
    def __init__(self, config: dict, logger=None):
        self.config = config
        self.log = logger or (lambda *_: None)
        self.adb = resolve_tool("adb", config.get("adb_path", ""))
        self.serial: str | None = None
        self.info: DeviceInfo | None = None
        self.input_latencies: list[float] = []
        self._shell: subprocess.Popen | None = None
        self._shell_lock = threading.Lock()

    def _close_shell(self) -> None:
        shell = self._shell
        self._shell = None
        if shell is not None:
            try:
                if shell.stdin:
                    shell.stdin.close()
            except Exception:
                pass
            try:
                shell.terminate()
                shell.wait(timeout=1.5)
            except Exception:
                try:
                    shell.kill()
                except Exception:
                    pass

    def _ensure_shell(self) -> subprocess.Popen:
        if self._shell is not None and self._shell.poll() is None:
            return self._shell
        self._close_shell()
        cmd = [self.adb]
        if self.serial:
            cmd += ["-s", self.serial]
        cmd.append("shell")
        self._shell = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            creationflags=NO_CONSOLE,
        )
        return self._shell

    def command(self, *args: str, timeout: float = 10) -> str:
        if self.serial:
            return run_checked([self.adb, "-s", self.serial, *args], timeout=timeout)
        return run_checked([self.adb, *args], timeout=timeout)

    def connect(self) -> DeviceInfo:
        self.serial = check_device(self.adb, self.config.get("device_serial", ""))
        model = self.command("shell", "getprop", "ro.product.model")
        size = self.command("shell", "wm", "size")
        density = self.command("shell", "wm", "density")
        m_size = re.search(r"Override size:\s*(\d+)x(\d+)", size, re.IGNORECASE) or re.search(
            r"(?:Physical size:\s*)?(\d+)x(\d+)", size, re.IGNORECASE
        )
        m_density = re.search(r"Override density:\s*(\d+)", density, re.IGNORECASE) or re.search(
            r"(?:Physical density:\s*)?(\d+)", density, re.IGNORECASE
        )
        if not m_size:
            raise RuntimeError(f"Could not read the Android display size: {size}")
        self.info = DeviceInfo(self.serial, model, (int(m_size[1]), int(m_size[2])), int(m_density[1]) if m_density else 0)
        self.log(f"Connected {model} ({self.serial}), {self.info.resolution[0]}x{self.info.resolution[1]}")
        return self.info

    def reconnect(self) -> DeviceInfo:
        with self._shell_lock:
            self._close_shell()
        self.serial = None
        last_error = None
        for attempt in range(1, int(self.config.get("reconnect_attempts", 10)) + 1):
            try:
                return self.connect()
            except Exception as exc:
                last_error = exc
                self.log(f"Device reconnect {attempt}: {exc}")
                time.sleep(min(2.0, attempt * 0.25))
        raise RuntimeError(f"Android device did not reconnect: {last_error}")

    def close(self) -> None:
        with self._shell_lock:
            self._close_shell()

    def touch(self, x_norm: float = 0.50, y_norm: float = 0.50) -> float:
        if not self.info:
            self.connect()
        w, h = self.info.resolution
        x = max(0, min(w - 1, round(x_norm * w)))
        y = max(0, min(h - 1, round(y_norm * h)))
        started = time.perf_counter()
        with self._shell_lock:
            try:
                shell = self._ensure_shell()
                assert shell.stdin is not None and shell.stdout is not None
                shell.stdin.write(f"cmd input tap {x} {y}; echo __TAP_OK__\n")
                shell.stdin.flush()
                while True:
                    line = shell.stdout.readline()
                    if not line:
                        raise RuntimeError("persistent adb shell closed")
                    if "__TAP_OK__" in line:
                        break
            except Exception:
                self._close_shell()
                self.command("shell", "input", "tap", str(x), str(y), timeout=3)
        elapsed = time.perf_counter() - started
        self.input_latencies.append(elapsed)
        if len(self.input_latencies) > 200:
            del self.input_latencies[:-200]
        return elapsed

    def launch(self) -> None:
        package = self.config["package_name"]
        resolved = self.command("shell", "cmd", "package", "resolve-activity", "--brief", package)
        component = next((line.strip() for line in resolved.splitlines() if line.strip().startswith(package + "/")), None)
        if not component:
            raise RuntimeError(f"No launch activity found for {package}: {resolved}")
        self.command("shell", "am", "start", "-W", "-n", component, timeout=30)

    def foreground_package(self) -> str | None:
        """Return Android's focused package, preferring the actual focused window."""
        window = self.command("shell", "dumpsys", "window", timeout=8)
        match = re.search(r"mCurrentFocus=Window\{[^}]*?\s([A-Za-z0-9_.]+)/", window)
        if match:
            return match.group(1)
        activities = self.command("shell", "dumpsys", "activity", "activities", timeout=8)
        match = re.search(r"mResumedActivity:.*?\s([A-Za-z0-9_.]+)/", activities)
        return match.group(1) if match else None

    def is_locked(self) -> bool:
        """Check keyguard state without trying to bypass the device lock."""
        policy = self.command("shell", "dumpsys", "window", "policy", timeout=8)
        return bool(re.search(r"\bmShowingLockscreen=true\b|\bmIsShowing=true\b|^\s*showing=true\s*$", policy, re.MULTILINE))

    def wake_display(self) -> None:
        power = self.command("shell", "dumpsys", "power", timeout=8)
        if re.search(r"mWakefulness=Asleep|Display Power: state=OFF", power):
            self.command("shell", "input", "keyevent", "KEYCODE_WAKEUP", timeout=3)
            time.sleep(.5)

    def ensure_game_foreground(self, force_restart: bool = False, timeout: float = 30) -> None:
        """Wake, launch and verify the configured game before gameplay input is sent."""
        package = self.config["package_name"]
        self.wake_display()
        if self.is_locked():
            raise DeviceLockedError("Android device is locked; unlock it to continue")
        if force_restart:
            self.force_stop()
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline and self.is_running():
                time.sleep(.2)
            if self.is_running():
                raise TimeoutError("Game process did not stop before startup")
        if self.foreground_package() != package:
            self.launch()
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.is_locked():
                raise DeviceLockedError("Android device became locked while opening the game")
            if self.foreground_package() == package:
                return
            time.sleep(.25)
        raise TimeoutError(f"Game did not become the foreground app (focused: {self.foreground_package()})")

    def force_stop(self) -> None:
        self.command("shell", "am", "force-stop", self.config["package_name"])

    def is_running(self) -> bool:
        try:
            state = self.command("shell", "pidof", self.config["package_name"])
            return bool(state.strip())
        except RuntimeError:
            return False

    def screenshot(self) -> bytes:
        command = [self.adb, "-s", self.serial or check_device(self.adb, self.config.get("device_serial", "")), "exec-out", "screencap", "-p"]
        proc = subprocess.run(command, capture_output=True, timeout=5,
                              creationflags=NO_CONSOLE)
        if proc.returncode or not proc.stdout.startswith(b"\x89PNG"):
            raise RuntimeError(f"ADB screenshot failed: {proc.stderr.decode(errors='replace')}")
        return proc.stdout
