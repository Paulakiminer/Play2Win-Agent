"""Online kinematic estimation calibrated for Flappy-style tap-reset physics."""

from __future__ import annotations

from dataclasses import dataclass
import time


DEFAULT_GRAVITY_NORM = 1.65      # screen heights / s^2 (measured ~1.667 at 60 FPS)
DEFAULT_TAP_VEL_NORM = -0.50     # screen heights / s set by each tap (measured ~-0.50)
DEFAULT_TAP_LATENCY_S = 0.032    # persistent-shell ADB touch latency


@dataclass
class MotionState:
    position: float | None = None
    velocity: float = 0.0
    acceleration: float = 0.0
    confidence: float = 0.0
    last_update: float | None = None


class PhysicsModel:
    def __init__(self, frame_height: float = 982.0):
        self.frame_height = max(1.0, float(frame_height))
        self.state = MotionState()
        self.gravity_norm: float = DEFAULT_GRAVITY_NORM
        self.tap_vel_norm: float = DEFAULT_TAP_VEL_NORM
        self.tap_latency_s: float = DEFAULT_TAP_LATENCY_S
        self.gravity: float | None = self.gravity_norm * self.frame_height
        self.tap_impulse: float | None = self.tap_vel_norm * self.frame_height
        self._prev_v: float | None = None
        self._tap_at: float | None = None
        self._tap_applied: bool = True
        self._tap_previous_state: tuple[float | None, bool] | None = None
        self.samples = 0
        self.tap_samples = 0
        self._tap_vel_samples: list[float] = []

    def observe(self, y: float, timestamp: float | None = None,
                frame_height: float | None = None) -> MotionState:
        if frame_height and frame_height > 0:
            self.frame_height = float(frame_height)
            self.gravity = self.gravity_norm * self.frame_height
            self.tap_impulse = self.tap_vel_norm * self.frame_height
        t = timestamp if timestamp is not None else time.perf_counter()
        s = self.state
        if s.position is None or s.last_update is None:
            s.position, s.last_update = float(y), t
            s.confidence = .25
            return s
        dt = t - s.last_update
        if dt < .008 or dt > .5:
            s.position, s.last_update = float(y), t
            return s
        h = self.frame_height
        measured_v = (float(y) - s.position) / dt
        max_v = 2.6 * h
        measured_v = max(-max_v, min(max_v, measured_v))

        # Apply expected tap velocity reset once tap_latency has elapsed if not yet observed.
        if self._tap_at is not None and not self._tap_applied and t - self._tap_at >= self.tap_latency_s:
            self._tap_applied = True
            if measured_v < -0.25 * h:
                v_norm = max(-0.56, min(-0.46, measured_v / h))
                self._tap_vel_samples.append(v_norm)
                self._tap_vel_samples = self._tap_vel_samples[-9:]
                med = sorted(self._tap_vel_samples)[len(self._tap_vel_samples) // 2]
                self.tap_vel_norm = max(-0.56, min(-0.46, 0.85 * self.tap_vel_norm + 0.15 * med))
                self.tap_impulse = self.tap_vel_norm * h
                self.tap_samples += 1

        if self._prev_v is not None and not (self._tap_at is not None and t - self._tap_at < .14):
            measured_a = (measured_v - self._prev_v) / dt
            measured_a = max(-6.0 * h, min(6.0 * h, measured_a))
            s.acceleration = .75 * s.acceleration + .25 * measured_a
            a_norm = measured_a / h
            if 1.35 <= a_norm <= 1.95:
                self.gravity_norm = max(1.45, min(1.85, 0.94 * self.gravity_norm + 0.06 * a_norm))
                self.gravity = self.gravity_norm * h
        else:
            s.acceleration = self.gravity_norm * h

        if self._tap_at is not None and 0.015 <= t - self._tap_at <= 0.12 and measured_v < -0.12 * h:
            # Blend aggressively toward observed post-tap upward velocity.
            s.velocity = .25 * s.velocity + .75 * measured_v
        else:
            s.velocity = .45 * s.velocity + .55 * measured_v

        s.position, s.last_update = float(y), t
        s.confidence = min(1.0, s.confidence + .04)
        self._prev_v = measured_v
        self.samples += 1
        return s

    def note_tap(self, timestamp: float | None = None) -> None:
        t = timestamp if timestamp is not None else time.perf_counter()
        self._tap_previous_state = (self._tap_at, self._tap_applied)
        self._tap_at = t
        self._tap_applied = False

    def cancel_tap(self, timestamp: float) -> None:
        """Undo the latest predicted tap when ADB reports it was not delivered."""
        if self._tap_at is None or abs(self._tap_at-float(timestamp)) > 1e-6:
            return
        if self._tap_previous_state is not None:
            self._tap_at, self._tap_applied = self._tap_previous_state
        else:
            self._tap_at, self._tap_applied = None, True
        self._tap_previous_state = None

    def predict(self, dt: float, taps: tuple[float, ...] = ()) -> float | None:
        s = self.state
        if s.position is None:
            return None
        h = self.frame_height
        g = self.gravity_norm * h
        v_tap = self.tap_vel_norm * h
        y = s.position
        v = s.velocity
        t_cur = 0.0
        for tap_t in sorted(taps):
            t_eff = max(t_cur, min(dt, tap_t + self.tap_latency_s))
            tau = t_eff - t_cur
            if tau > 0:
                y += v * tau + 0.5 * g * tau * tau
                v += g * tau
            v = v_tap
            t_cur = t_eff
        tau = max(0.0, dt - t_cur)
        if tau > 0:
            y += v * tau + 0.5 * g * tau * tau
        return y

    def report(self) -> dict:
        return {
            "position": self.state.position,
            "velocity": self.state.velocity,
            "acceleration": self.state.acceleration,
            "gravity": self.gravity,
            "gravity_norm": self.gravity_norm,
            "tap_impulse": self.tap_impulse,
            "tap_vel_norm": self.tap_vel_norm,
            "samples": self.samples,
            "tap_samples": self.tap_samples,
            "confidence": self.state.confidence,
        }
