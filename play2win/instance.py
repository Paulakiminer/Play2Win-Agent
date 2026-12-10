"""Windows single-instance coordination for safe restart/resume requests."""

from __future__ import annotations

import ctypes
import hashlib
import os
from pathlib import Path


class InstanceGuard:
    def __init__(self, app_root: str | Path):
        self._kernel = None
        self._mutex = None
        self._event = None
        root = str(Path(app_root).resolve()).lower().encode("utf-8")
        suffix = hashlib.sha256(root).hexdigest()[:16]
        self._mutex_name = f"Local\\Play2Win.Agent.{suffix}"
        self._event_name = f"Local\\Play2Win.Resume.{suffix}"

    def acquire_or_signal(self) -> bool:
        """Return true for the primary process; signal the primary otherwise."""
        if os.name != "nt":
            return True
        self._kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        self._kernel.CreateEventW.restype = ctypes.c_void_p
        self._kernel.CreateEventW.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_wchar_p]
        self._kernel.CreateMutexW.restype = ctypes.c_void_p
        self._kernel.CreateMutexW.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_wchar_p]
        self._kernel.SetEvent.argtypes = [ctypes.c_void_p]
        self._kernel.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        self._kernel.ReleaseMutex.argtypes = [ctypes.c_void_p]
        self._kernel.CloseHandle.argtypes = [ctypes.c_void_p]

        # Create the shared event first so a racing second launch can always
        # notify the primary process after it observes the named mutex.
        self._event = self._kernel.CreateEventW(None, False, False, self._event_name)
        if not self._event:
            raise ctypes.WinError(ctypes.get_last_error())
        self._mutex = self._kernel.CreateMutexW(None, True, self._mutex_name)
        if not self._mutex:
            self._kernel.CloseHandle(self._event)
            self._event = None
            raise ctypes.WinError(ctypes.get_last_error())
        if ctypes.get_last_error() == 183:  # ERROR_ALREADY_EXISTS
            self._kernel.SetEvent(self._event)
            self._kernel.CloseHandle(self._event)
            self._kernel.CloseHandle(self._mutex)
            self._event = self._mutex = None
            return False
        return True

    def consume_resume_request(self) -> bool:
        return bool(self._event and self._kernel.WaitForSingleObject(self._event, 0) == 0)

    def close(self) -> None:
        if not self._kernel:
            return
        if self._mutex:
            self._kernel.ReleaseMutex(self._mutex)
            self._kernel.CloseHandle(self._mutex)
            self._mutex = None
        if self._event:
            self._kernel.CloseHandle(self._event)
            self._event = None
