"""Short-horizon predictive controller calibrated to Flappy-style tap-reset kinematics."""

from __future__ import annotations

from dataclasses import dataclass
import time

from .player_physics import PhysicsModel
from .game_screen_vision import Scene, ScreenState


@dataclass
class ControlParams:
    target_y: float = .52
    safety_margin: float = .045
    tap_cooldown: float = .11
    max_taps_per_second: float = 9.0
    horizon_s: float = .90
    orb_risk_budget: float = .18


@dataclass
class Decision:
    tap: bool = False
    reason: str = "waiting for a reliable observation"
    risk: float = 0.0
    predicted: list[float] | None = None
    target_y: float | None = None
    parameters: dict | None = None


class PredictiveController:
    def __init__(self, physics: PhysicsModel, params: ControlParams | None = None):
        self.player_physics = physics
        self.params = params or ControlParams()
        self.last_tap = 0.0
        self.tap_times: list[float] = []
        self.power_active_until = 0.0
        self.taps_total = 0
        self.last_reason = ""
        self._previous_last_tap = 0.0

    def _simulate_policy(self, y0: float, v0: float, g: float, v_tap: float,
                         latency: float, cooldown: float, first_tap_at: float | None,
                         horizon: float, target_y: float, safe_low: float,
                         safe_high: float, step_dt: float = 0.03) -> tuple[float, list[float]]:
        """Roll out tap-reset kinematics with feedback follow-up taps and score corridor safety."""
        y, v = y0, v0
        last_tap = -10.0
        pending_tap = first_tap_at
        cost = 0.0
        pts: list[float] = []
        t = 0.0
        steps = max(4, int(round(horizon / step_dt)))
        dt = horizon / steps
        for _ in range(steps):
            if pending_tap is not None and t >= pending_tap + latency:
                v = v_tap
                last_tap = pending_tap
                pending_tap = None
            elif pending_tap is None and (t - last_tap >= cooldown):
                # Closed-loop future tap rule inside rollout: tap if falling below target
                # and tapping won't overshoot the upper safety bound.
                y_at_lat = y + v * latency + 0.5 * g * latency * latency
                peak_after_tap = y_at_lat - (v_tap * v_tap) / (2.0 * g)
                coast_peak = (y - (v * v) / (2.0 * g)) if v < 0 else y
                if (y_at_lat + 0.035 * max(0.0, v) > target_y + 0.022
                        and peak_after_tap >= safe_low - 0.015
                        and (v >= -0.22 or coast_peak > target_y + 0.015)):
                    pending_tap = t
            y += v * dt + 0.5 * g * dt * dt
            v += g * dt
            t += dt
            pts.append(y)
            if y < safe_low:
                cost += 12.0 + (safe_low - y) * 40.0
            elif y > safe_high:
                cost += 12.0 + (y - safe_high) * 40.0
            if y < 0.04 or y > 0.96:
                cost += 25.0
            cost += 0.25 * abs(y - target_y)
        return cost, pts

    def decide(self, scene: Scene, frame_height: int, now: float | None = None,
               frame_width: int | None = None) -> Decision:
        now = now if now is not None else time.perf_counter()
        if scene.state != ScreenState.PLAYING:
            return Decision(reason=f"state={scene.state.value}")

        if scene.player is None:
            return self._decide_during_detection_dropout(frame_height, now)

        h = max(1, frame_height)
        y_norm = scene.player[1] / h
        motion = self.player_physics.state
        v_norm = motion.velocity / h
        g = self.player_physics.gravity_norm
        v_tap = self.player_physics.tap_vel_norm
        latency = self.player_physics.tap_latency_s

        cooldown = max(0.09, min(0.22, self.params.tap_cooldown))
        self.tap_times = [t for t in self.tap_times if now - t < 1.0]
        allowed = (now - self.last_tap >= cooldown) and (len(self.tap_times) < self.params.max_taps_per_second)

        gap = scene.gap
        margin = self.params.safety_margin
        if scene.power_active:
            margin = max(.022, margin * .55)
        elif scene.shields == 0:
            margin = max(margin, .048)

        jump_h = (v_tap * v_tap) / (2.0 * g)  # ~0.076 screen height per tap
        baseline_reference_y = None
        if gap:
            gap_h = max(0.08, gap[1] - gap[0])
            margin = min(margin, max(.018, gap_h * .25))
            safe_low = gap[0] + margin
            safe_high = gap[1] - margin
            gap_center = (gap[0] + gap[1]) * 0.5
            # A tap lifts the craft by ~jump_h, so tapping at gap_center + jump_h*0.42
            # keeps the entire sawtooth arc centered inside the opening.
            ideal_trough = gap_center + jump_h * 0.42
            min_safe_trough = gap[0] + 0.025 + jump_h
            max_safe_trough = gap[1] - 0.030
            if min_safe_trough <= max_safe_trough:
                reference_y = max(min_safe_trough, min(max_safe_trough, ideal_trough))
            else:
                reference_y = max(safe_low, min(safe_high, ideal_trough))
        else:
            safe_low = margin
            safe_high = 1.0 - margin
            reference_y = self.params.target_y + jump_h * 0.35
        baseline_reference_y = reference_y
        baseline_reference_y = reference_y

        # Estimate arrival and pillar crossing horizon.
        # Use the measured captured-frame width. Inferring screen width from
        # player x breaks ETA/crossing decisions when vision detects the
        # player near the edge or the camera/crop changes.
        frame_w = max(1.0, float(frame_width if frame_width else h * 0.45))
        speed_norm = (scene.obstacle_speed / frame_w) if (scene.obstacle_speed and scene.obstacle_speed > 20) else 0.50
        dx_norm = ((scene.next_obstacle_x - scene.player[0]) / frame_w) if scene.next_obstacle_x is not None else 0.65
        crossing = dx_norm <= 0.16
        horizon = self.params.horizon_s
        if scene.next_obstacle_x is not None:
            eta = max(0.22, (max(0.0, dx_norm) + 0.14) / max(0.20, speed_norm))
            horizon = min(horizon, max(0.35, eta))

        # Target safe green/blue orbs inside the safe corridor without risking wall contact.
        orb_target = None
        if scene.orbs and scene.player and gap:
            candidates = []
            for orb in scene.orbs:
                if orb.kind == "green" and scene.shields is not None and scene.shields >= 2:
                    continue
                if orb.kind == "blue" and scene.power_active:
                    continue
                dx = orb.x - scene.player[0]
                if dx < -frame_w * 0.02:
                    continue
                orb_y = orb.y / h
                if gap:
                    edge = margin + max(0.008, orb.radius / h * 0.5)
                    if not (gap[0] + edge <= orb_y <= gap[1] - edge):
                        continue
                eta_orb = max(0.02, dx / max(50.0, scene.obstacle_speed or frame_w * 0.5))
                if eta_orb <= horizon + 0.15:
                    candidates.append((0 if orb.kind == "green" else 1, eta_orb, orb_y, orb.kind))
            if candidates:
                _, eta_orb, orb_y, orb_kind = min(candidates)
                desired_trough = orb_y + jump_h * 0.40
                if gap:
                    min_t = gap[0] + 0.025 + jump_h
                    max_t = gap[1] - 0.028
                    desired_trough = max(min_t, min(max_t, desired_trough)) if min_t <= max_t else reference_y
                # Keep the target inside the safe corridor, then apply only a
                # small bias toward the collectible. A broader route trial
                # failed to improve real-game outcomes and remains separate.
                desired_trough = max(safe_low, min(safe_high, desired_trough))
                max_orb_bias = max(.025, min(.05, jump_h * .40))
                if abs(desired_trough - baseline_reference_y) <= max_orb_bias:
                    orb_target = (eta_orb, desired_trough, orb_kind)
                    reference_y = desired_trough

        # Compare tapping now vs waiting one reaction step (0.045s).
        tap_cost, tap_pts = self._simulate_policy(
            y_norm, v_norm, g, v_tap, latency, cooldown, 0.0,
            horizon, reference_y, safe_low, safe_high
        )
        wait_cost, wait_pts = self._simulate_policy(
            y_norm, v_norm, g, v_tap, latency, cooldown, None,
            horizon, reference_y, safe_low, safe_high
        )

        # Match the crossing-window safety term from the controller snapshot
        # nearest the verified 1,519 run. Evaluate the predicted center while
        # the gate edge and body cross the player, not just the general horizon.
        crossing_eta = max(0.0, dx_norm) / max(0.20, speed_norm)
        def gate_crossing_penalty(points: list[float]) -> float:
            if not gap or crossing_eta > horizon or len(points) < 2:
                return 0.0
            penalties=[]
            for offset in (0.0, .025, .055):
                at=min(horizon,crossing_eta + offset / max(.20,speed_norm))
                idx=min(len(points)-1,max(0,round(at / horizon * (len(points)-1))))
                y=points[idx]
                if y < safe_low:
                    penalties.append(24.0 + (safe_low-y)*180.0)
                elif y > safe_high:
                    penalties.append(24.0 + (y-safe_high)*180.0)
                else:
                    clearance=min(y-safe_low,safe_high-y)
                    penalties.append(max(0.0, .025-clearance)*90.0)
            return sum(penalties)/len(penalties)

        tap_cost += gate_crossing_penalty(tap_pts)
        wait_cost += gate_crossing_penalty(wait_pts)

        # Analytic safety & climb triggers.
        dt_react = 0.045
        y_react = y_norm + v_norm * dt_react + 0.5 * g * dt_react * dt_react
        v_react = v_norm + g * dt_react
        y_at_lat = y_norm + v_norm * latency + 0.5 * g * latency * latency
        peak_if_tap = y_at_lat - jump_h
        coast_peak = (y_norm - (v_norm * v_norm) / (2.0 * g)) if v_norm < 0 else y_norm

        need_lift = (y_react + 0.038 * max(0.0, v_react) > reference_y)
        if coast_peak <= reference_y - jump_h * 0.75 and v_norm < -0.22 and y_react < safe_high - 0.025:
            need_lift = False

        # Hard ceiling guard: use conservative max jump height so parameter jitter never bonks top wall.
        guard_jump = max(jump_h, 0.088)
        top_limit = (gap[0] + 0.028) if gap else 0.08
        bot_limit = (gap[1] - 0.028) if gap else 0.90
        ceiling_danger = ((y_at_lat - guard_jump) < top_limit) and (y_react < bot_limit)
        # Preserve the empirically successful lower-bound guard from the
        # controller snapshot closest to the verified 1,519-point run. The
        # stricter recent guard suppressed 84 of 194 taps on that exact trace.
        # Keep the regular global tap cooldown and tap-rate limit above; do not
        # add a second lower-edge cooldown based on stale height/velocity.
        floor_emergency = (y_react + 0.03 * max(0.0, v_react) > bot_limit) or (y_norm > 0.90)

        tap = allowed and (floor_emergency or (not ceiling_danger and (need_lift or tap_cost + 0.35 < wait_cost)))
        best_cost = tap_cost if tap else wait_cost
        best_path = [p * h for p in (tap_pts if tap else wait_pts)]
        # `risk` is a geometric danger index, not a probability. Base it on
        # predicted clearance from a wall/gap edge so it has a meaningful,
        # monotone relationship to collision outcomes for later empirical
        # calibration from the tap-action ledger.
        normalized_path=[p / h for p in best_path]
        min_clearance=min((min(y-safe_low,safe_high-y) for y in normalized_path),default=0.0)
        risk=min(1.0,max(0.0,1.0-min_clearance/max(.015,margin)))

        reason = "coasting inside safe corridor"
        if floor_emergency and tap:
            reason = "lower boundary guard; tap"
        elif tap and crossing:
            reason = "holding safe height inside gate"
        elif tap:
            reason = "predictive tap toward gap"
        elif ceiling_danger:
            reason = "upper wall guard; coasting"
        elif not allowed and need_lift:
            reason = "cooldown; tracking"
        if orb_target and risk < self.params.orb_risk_budget:
            reason = f"tracking {orb_target[2]} orb safely"

        self.last_reason = reason
        return Decision(
            tap, reason, risk, best_path, reference_y,
            {"target_y": self.params.target_y, "safety_margin": self.params.safety_margin,
             "tap_cooldown": self.params.tap_cooldown,
             "orb_target_kind": orb_target[2] if orb_target else None,
             "orb_target_y_norm": orb_target[1] if orb_target else None,
             "orb_target_eta_s": orb_target[0] if orb_target else None},
        )

    def _decide_during_detection_dropout(self, frame_height: int, now: float) -> Decision:
        """Use a short physics projection to rescue a falling craft during CV loss.

        This path is deliberately bounded: it only acts for a brief interval
        after the last measured player position and only taps when the
        projected trajectory reaches the bottom danger band. It cannot turn
        into a fixed-rate tap macro or continue on stale state indefinitely.
        """
        motion = self.player_physics.state
        if motion.position is None or motion.last_update is None:
            return Decision(reason="player detection lost; waiting for a measured trajectory")
        elapsed = now - motion.last_update
        # The old 0.65s cutoff made the agent go idle while the game still
        # reported PLAYING. Recent traces show the player can stay undetected
        # for seconds after reaching the bottom. Keep a bounded, predictive
        # recovery window; stop once the state is too stale to trust.
        if elapsed < 0 or elapsed > 1.50:
            return Decision(reason="player detection lost; trajectory is too stale for safe control")

        h = max(1.0, float(frame_height or self.player_physics.frame_height))
        lead = max(0.10, self.player_physics.tap_latency_s + 0.065)
        tap_offsets: tuple[float, ...] = ()
        # If a tap was already sent after the last measured frame, account for
        # its delayed velocity reset so we do not reflexively double-tap.
        if self.last_tap > motion.last_update:
            tap_offsets = (max(0.0, self.last_tap - motion.last_update),)

        projected_now = self.player_physics.predict(elapsed, tap_offsets)
        projected_ahead = self.player_physics.predict(elapsed + lead, tap_offsets)
        if projected_now is None or projected_ahead is None:
            return Decision(reason="player detection lost; trajectory unavailable")

        current_y = projected_now / h
        future_y = projected_ahead / h
        # Estimate velocity from the same trajectory used for position. In
        # particular, account for an accepted tap since the last visible
        # player frame; using the pre-tap velocity here caused repeated rescue
        # taps while the craft was already rising.
        g = self.player_physics.gravity_norm * h
        velocity_now = motion.velocity + g * elapsed
        if tap_offsets:
            tap_effective_at = tap_offsets[-1] + self.player_physics.tap_latency_s
            if elapsed >= tap_effective_at:
                velocity_now = self.player_physics.tap_vel_norm * h + g * (elapsed - tap_effective_at)
        velocity_ahead = velocity_now + g * lead
        falling = velocity_ahead > 0.0
        danger = ((current_y >= 0.90 and velocity_now > 0.0)
                  or (falling and future_y >= 0.94))
        self.tap_times = [t for t in self.tap_times if now - t < 1.0]
        # A rescue input needs time to affect the craft and produce a new
        # trajectory observation. Keep it event-driven, at most about 3/s.
        cooldown = max(0.24, min(0.36, self.params.tap_cooldown * 2.5))
        allowed = now - self.last_tap >= cooldown and len(self.tap_times) < self.params.max_taps_per_second
        if danger and allowed:
            self.last_reason = "player detection lost; predicted lower-bound rescue tap"
            return Decision(
                tap=True,
                reason=self.last_reason,
                risk=1.0,
                predicted=[projected_now, projected_ahead],
                target_y=h * 0.88,
                parameters={"dropout_elapsed_s": elapsed, "projected_y": future_y},
            )
        reason = "player detection lost; tracking predicted trajectory"
        if danger and not allowed:
            reason = "player detection lost; rescue tap rate-limited"
        self.last_reason = reason
        return Decision(
            reason=reason,
            risk=min(1.0, max(0.0, (future_y - 0.90) * 10.0)),
            predicted=[projected_now, projected_ahead],
            target_y=h * 0.88,
            parameters={"dropout_elapsed_s": elapsed, "projected_y": future_y},
        )

    def register_tap(self, timestamp: float) -> None:
        """Record an ADB-accepted tap in controller and physics state."""
        t=float(timestamp)
        self._previous_last_tap=self.last_tap
        self.last_tap=t
        self.tap_times.append(t)
        self.taps_total+=1
        self.player_physics.note_tap(t)

    def cancel_tap(self,timestamp:float) -> None:
        """Revert a tap prediction if the device command failed."""
        t=float(timestamp)
        if abs(self.last_tap-t)>1e-6:
            return
        self.tap_times=[x for x in self.tap_times if abs(x-t)>1e-6]
        self.last_tap=self._previous_last_tap
        self.taps_total=max(0,self.taps_total-1)
        self.player_physics.cancel_tap(t)

    def learn_after_attempt(self, duration: float, score: int, collisions: int) -> dict:
        """Keep bounded telemetry without destabilizing calibrated physics."""
        reward = float(score) + min(duration, 120.0) * .35 - collisions * 3.0
        return {
            "reward": reward,
            "tap_cooldown_before": self.params.tap_cooldown,
            "tap_cooldown_after": self.params.tap_cooldown,
            "target_y": self.params.target_y,
        }
