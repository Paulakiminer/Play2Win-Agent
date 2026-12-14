"""Throttled local OCR and conservative handling for in-game dialogs."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import re
import time

import cv2
import numpy as np

from .game_screen_vision import Scene, ScreenState


@dataclass
class PopupObservation:
    kind: str
    text: str
    button: tuple[float, float] | None


class PopupMonitor:
    """Detect dialogs without blocking the frame loop; only expose safe buttons."""

    # The scrcpy window can be much smaller than the phone's screen. At a
    # ~226 px tall capture Windows OCR returned nothing at all for the contest
    # notice, so the dialog was detected but never classified and therefore
    # never dismissed. OCR input is normalised to this height first.
    OCR_HEIGHT = 900

    def __init__(self, reader, interval_s: float = 1.0):
        self.reader = reader
        self.interval_s = interval_s
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="play2win-popup-ocr")
        self.future: Future | None = None
        self.last_submit = 0.0
        self.last_text = ""
        self.last_kind: str | None = None
        self.last_result_at = 0.0

    @staticmethod
    def _center_dialog_button(frame: np.ndarray) -> tuple[float, float] | None:
        h, w = frame.shape[:2]
        y0, y1 = int(h * .30), int(h * .72)
        x0, x1 = int(w * .12), int(w * .88)
        hsv = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
        saturation = hsv[:, :, 1]
        value = hsv[:, :, 2]
        mask = np.where(((saturation >= 95) & (value >= 145)) |
                        ((saturation < 95) & (value >= 225)), 255, 0).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        n, _, stats, centers = cv2.connectedComponentsWithStats(mask)
        for i in sorted(range(1, n), key=lambda k: stats[k, cv2.CC_STAT_AREA], reverse=True):
            bw = int(stats[i, cv2.CC_STAT_WIDTH])
            bh = int(stats[i, cv2.CC_STAT_HEIGHT])
            area = int(stats[i, cv2.CC_STAT_AREA])
            if (w * .27 <= bw <= w * .72 and h * .012 <= bh <= h * .065 and
                    bw >= bh * 3 and area >= w * h * .0035):
                cx, cy = centers[i]
                return ((x0 + float(cx)) / w, (y0 + float(cy)) / h)
        return None

    @staticmethod
    def _classify_text(text: str, has_button: bool) -> str | None:
        normalized = re.sub(r"[^A-Z0-9]+", " ", text.upper()).strip()
        if "NO ACTIVE CONTEST" in normalized or "THERE IS NO ACTIVE CONTEST" in normalized:
            return "no_active_contest"
        # A full-screen ad can be a video/interstitial with its close control
        # at the bottom, so the top-right X detector will not classify it.
        # Requiring both the CTA and close label distinguishes that layout from
        # the game's menu and the centered contest notice.
        if "LEARN MORE" in normalized and "CLOSE" in normalized:
            return "advertisement"
        if has_button and any(word in normalized for word in (
                "NOTICE", "WARNING", "ERROR", "CONNECTION", "NETWORK", "UPDATE", "PERMISSION")):
            return "unknown"
        return None

    def _ocr_input(self, frame: np.ndarray) -> np.ndarray:
        """Return a frame copy scaled up enough for OCR to read dialog text."""
        h = frame.shape[0]
        if h <= 0 or h >= self.OCR_HEIGHT:
            return frame.copy()
        scale = self.OCR_HEIGHT / h
        return cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    def observe(self, frame: np.ndarray, scene: Scene) -> PopupObservation | None:
        now = time.monotonic()
        # A visible player in a PLAYING frame is the normal hot path. Restrict
        # the full-frame HSV/connected-components button scan to transition or
        # dialog states so popup recovery does not tax every gameplay frame.
        inspect_for_button=(scene.player is None or scene.state in
                            (ScreenState.UNKNOWN,ScreenState.LOADING) or
                            (self.last_kind is not None and now-self.last_result_at<=2.5))
        button = self._center_dialog_button(frame) if inspect_for_button else None
        if self.future is not None and self.future.done():
            try:
                text = self.future.result() or ""
            except Exception:
                text = ""
            self.last_text = text
            self.last_kind = self._classify_text(text, button is not None)
            self.last_result_at = now
            self.future = None

        # OCR runs on one worker, at low frequency and only where a missing
        # player or a centered dialog button suggests a transition or overlay.
        inspect_screen = scene.state in (ScreenState.PLAYING, ScreenState.UNKNOWN,
                                         ScreenState.LOADING) and scene.player is None
        if (self.future is None and (inspect_screen or button is not None) and
                now - self.last_submit >= self.interval_s):
            self.future = self.pool.submit(self.reader.read_text, self._ocr_input(frame))
            self.last_submit = now

        if self.last_kind and now - self.last_result_at <= 2.5:
            # The known contest notice is dismissed only through its detected
            # yellow button. Other recognized dialogs pause play and wait.
            return PopupObservation(self.last_kind, self.last_text, button)
        if button is not None and scene.state not in (ScreenState.GAME_OVER, ScreenState.REVIVE, ScreenState.AD):
            return PopupObservation("checking", "", button)
        return None

    def close(self):
        self.pool.shutdown(wait=False, cancel_futures=True)
