"""Calibrated 2-D local development simulator; never claims phone performance.

The physics, obstacle speed and gap size come from recorded phone gameplay.
What the simulator adds is a *reachable* gate sequence: the first gate is
aligned with the craft and later gates move at most a bounded distance, so a
policy can actually learn to pass them. The previous version spawned gaps at
random screen positions with only ~12 decision steps to reach them, which no
policy could survive; training there produced models that scored zero.
"""
from __future__ import annotations

import sqlite3
import statistics

import gymnasium as gym
import numpy as np
from gymnasium import spaces

DEFAULT_FRAME_W = 442.0
DEFAULT_FRAME_H = 982.0
PLAYER_X = 0.22


def _clamp(value, low, high):
    return float(max(low, min(high, value)))


def calibrate(db_path, frame_height=982):
    c = sqlite3.connect(f'file:{db_path}?mode=ro', uri=True)
    c.row_factory = sqlite3.Row
    frames = c.execute(
        "select attempt_id,timestamp,player_y,velocity,acceleration,action,obstacle_x,"
        "gap_top,gap_bottom from frames where state='playing' and player_y is not null "
        "order by attempt_id,timestamp").fetchall()
    frames_columns = {r[1] for r in c.execute("pragma table_info(frames)")}
    c.close()

    waits, impulses, periods, passage_gaps, wall_speeds = [], [], [], [], []
    previous = None
    for r in frames:
        if previous and previous['attempt_id'] == r['attempt_id']:
            dt = r['timestamp'] - previous['timestamp']
            if .04 <= dt <= .4:
                periods.append(dt)
            if r['action'] == 'wait' and r['acceleration'] is not None and abs(r['acceleration']) < 1800:
                waits.append(float(r['acceleration']))
            if previous['action'] == 'tap' and r['velocity'] is not None and previous['velocity'] is not None:
                dv = float(r['velocity'] - previous['velocity'])
                if 20 < abs(dv) < 1800:
                    impulses.append(abs(dv))
            if r['gap_top'] is not None and r['gap_bottom'] is not None:
                # frames store the normalised gap fraction, not device pixels.
                height = r['gap_bottom'] - r['gap_top']
                if .06 <= height <= .50:
                    passage_gaps.append(height)
            if r['obstacle_x'] is not None and previous['obstacle_x'] is not None and dt > 0:
                speed = (previous['obstacle_x'] - r['obstacle_x']) / dt
                if 20 < speed < 1200:
                    wall_speeds.append(speed)
        previous = r

    # The observation stream adds gap size and obstacle speed without inventing
    # actions or rewards; player dynamics still come from action-labelled frames.
    live_rows = []
    try:
        c = sqlite3.connect(f'file:{db_path}?mode=ro', uri=True)
        c.row_factory = sqlite3.Row
        live_rows = c.execute(
            "select ts_capture,player_y,obstacle_x,gap_top,gap_bottom,obstacle_speed,"
            "capture_w,capture_h,state from observations where state='playing' "
            "and player_y is not null order by ts_capture").fetchall()
        c.close()
    except sqlite3.Error:
        pass
    live_periods, live_gaps, live_walls = [], [], []
    prev = None
    capture_w, capture_h = DEFAULT_FRAME_W, DEFAULT_FRAME_H
    for r in live_rows:
        capture_w = r['capture_w'] or capture_w
        capture_h = r['capture_h'] or capture_h
        if prev:
            dt = r['ts_capture'] - prev['ts_capture']
            if 0 < dt < .5:
                live_periods.append(dt)
            if dt > 0 and r['obstacle_x'] is not None and prev['obstacle_x'] is not None:
                speed = (prev['obstacle_x'] - r['obstacle_x']) / dt
                if 20 < speed < 1200:
                    live_walls.append(speed)
        if r['gap_top'] is not None and r['gap_bottom'] is not None:
            height = r['gap_bottom'] - r['gap_top']
            if .06 <= height <= .50:
                live_gaps.append(height)
        if r['obstacle_speed'] is not None and 20 < abs(r['obstacle_speed']) < 1200:
            live_walls.append(abs(r['obstacle_speed']))
        prev = r
    capture_h = frame_height or capture_h

    gravity = _clamp(statistics.median(waits) if waits else 300.0, 120.0, 520.0)
    tap_impulse = _clamp(statistics.median(impulses) if impulses else 360.0, 120.0, 700.0)
    period = _clamp(statistics.median(live_periods or periods) if (live_periods or periods) else .12, .08, .16)
    gap_samples = live_gaps or passage_gaps or [.22]
    gap_fraction = _clamp(statistics.median(gap_samples), .16, .34)
    wall_speed = _clamp(statistics.median(live_walls or wall_speeds) if (live_walls or wall_speeds) else 220.0, 120.0, 420.0)
    return {
        'gravity_px_s2': gravity,
        'tap_impulse_px_s': tap_impulse,
        'decision_period_s': period,
        'median_gap_fraction': gap_fraction,
        'wall_speed_px_s': wall_speed,
        'frame_w': float(capture_w),
        'frame_h': float(capture_h),
        'samples': {
            'wait_acceleration': len(waits),
            'tap_impulse': len(impulses),
            'frame_period': len(periods),
            'gap_historical': len(passage_gaps),
            'gap_live': len(live_gaps),
            'wall_speed_historical': len(wall_speeds),
            'wall_speed_live': len(live_walls),
        },
    }


class CalibratedRunnerEnv(gym.Env):
    """Fast procedural gap runner, calibrated from observed game motion/gaps."""

    metadata = {'render_modes': []}
    GATE_SPAWN_X = 1.0
    # One gate arrives every (1-player_x)/wall_speed seconds. The craft can fall
    # ~0.5*g*T^2 and climb only ~V^2/(2g) per tap, so a larger jump than this is
    # physically unreachable and made every policy die at the second gate.
    MAX_GAP_SHIFT = 0.13

    def __init__(self, calibration, seed=11, max_steps=900):
        super().__init__()
        self.p = calibration
        self.max_steps = max_steps
        from .reinforcement_learning import OBSERVATION_HIGH, OBSERVATION_LOW
        self.observation_space = spaces.Box(OBSERVATION_LOW, OBSERVATION_HIGH, dtype=np.float32)
        self.action_space = spaces.Discrete(2)
        fw = float(calibration.get('frame_w') or DEFAULT_FRAME_W)
        fh = float(calibration.get('frame_h') or DEFAULT_FRAME_H)
        self.dt = _clamp(calibration.get('decision_period_s', .12), .08, .16)
        # Screen coordinates: y grows downward, a tap gives upward velocity.
        self.gravity = _clamp(calibration.get('gravity_px_s2', 260.0) / fh, .18, .70)
        self.impulse = _clamp(calibration.get('tap_impulse_px_s', 320.0) / fh, .15, .90)
        self.base_gap_h = _clamp(calibration.get('median_gap_fraction', .21), .16, .34)
        self.base_wall_speed = _clamp(calibration.get('wall_speed_px_s', 250.0) / fw, .30, .85)
        self.gap_h = self.base_gap_h
        self.wall_speed = self.base_wall_speed
        self.rng = np.random.default_rng(seed)
        self.player_x = PLAYER_X
        self.steps = 0
        self.passages = 0
        self.episode_reward = 0.0
        self._place_player()

    def _place_player(self):
        # Difficulty growth is per episode; without this reset each evaluation
        # episode inherited the previous episode's shrunk gap and faster walls.
        self.gap_h = self.base_gap_h
        self.wall_speed = self.base_wall_speed
        self.y = .50
        self.v = 0.0
        self.shields = int(self.rng.integers(0, 3))
        self.blue = 0.0
        self.power_until = 0.0
        self.prev_action = 0
        self.center = self.y
        self.gap_x = self.GATE_SPAWN_X
        self._gate_pending = True

    def _obs(self):
        gap_lower = self.center - self.gap_h / 2
        gap_upper = self.center + self.gap_h / 2
        distance = float(np.clip(self.gap_x - self.player_x, 0.0, 1.0))
        obs = np.asarray([
            float(np.clip(self.y, 0.0, 1.0)),
            float(np.clip(self.v, -1.0, 1.0)),
            float(np.clip(self.gravity, -1.0, 1.0)),
            float(np.clip(self.v * 2.0, -1.0, 1.0)),
            float(np.clip((gap_lower + gap_upper) / 2, 0.0, 1.0)),
            float(np.clip(self.gap_h, 0.0, 1.0)),
            distance,
            float(np.clip(self.wall_speed, 0.0, 1.0)),
            float(np.clip(self.shields / 2.0, 0.0, 1.0)),
            float(np.clip(self.blue / 5.0, 0.0, 1.0)),
            float(self.power_until > 0),
            float(self.prev_action),
            1.0,
        ], np.float32)
        return np.clip(obs, self.observation_space.low, self.observation_space.high)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.steps = 0
        self.passages = 0
        self.episode_reward = 0.0
        self._place_player()
        return self._obs(), {'simulated': True}

    def _next_center(self):
        low = self.gap_h / 2 + .05
        high = 1.0 - self.gap_h / 2 - .05
        shift = float(self.rng.uniform(-self.MAX_GAP_SHIFT, self.MAX_GAP_SHIFT))
        return _clamp(self.center + shift, low, high)

    def step(self, action):
        action = int(action)
        if action not in (0, 1):
            raise ValueError('action must be WAIT(0) or TAP(1)')
        self.prev_action = action
        self.v += self.gravity * self.dt
        if action == 1:
            self.v -= self.impulse
        self.y += self.v * self.dt
        self.gap_x -= self.wall_speed * self.dt
        if self.power_until > 0:
            self.power_until = max(0.0, self.power_until - self.dt)

        # Dense shaping: closeness to the opening being approached. This is the
        # real objective (not a proxy), and without it episodes end at the first
        # gate far too often for the sparse passage/death reward to teach anything.
        error = abs(self.y - self.center)
        alignment = 0.12 * (1.0 - min(1.0, error / 0.5))
        reward = -0.001 + alignment
        parts = {'time': -0.001, 'alignment': alignment}
        info = {'simulated': True, 'reward_components': parts}
        terminated = False

        if self.gap_x <= self.player_x and self._gate_pending:
            self._gate_pending = False
            half = self.gap_h / 2 - .015
            if abs(self.y - self.center) <= half:
                self.passages += 1
                reward += 1.0
                parts['obstacle_passage'] = 1.0
                info['event'] = 'obstacle_passage'
                if self.rng.random() < .14:
                    self.shields = min(2, self.shields + 1)
                    reward += .25
                    parts['green_orb'] = .25
                if self.rng.random() < .20:
                    self.blue = min(5.0, self.blue + 1)
                    reward += .15
                    parts['blue_orb'] = .15
                    if self.blue >= 5:
                        self.blue = 0.0
                        self.power_until = 6.0
                        reward += .35
                        parts['power_up'] = .35
                self.center = self._next_center()
                self.gap_x = self.GATE_SPAWN_X
                self._gate_pending = True
                # Difficulty rises with progress, as in the observed game.
                self.gap_h = _clamp(self.gap_h - .0015, .15, .34)
                self.wall_speed = min(.90, self.wall_speed + .002)
            elif self.power_until > 0:
                # An active power-up survives contact but is consumed.
                self.power_until = 0.0
                reward -= .30
                parts['power_absorbed_hit'] = -.30
                self.center = self._next_center()
                self.gap_x = self.GATE_SPAWN_X
                self._gate_pending = True
            else:
                reward -= 1.0
                parts['death'] = -1.0
                terminated = True
                info['event'] = 'death'

        if self.y < .03 or self.y > .97:
            if not terminated:
                reward -= 1.0
                parts['boundary_death'] = -1.0
                info['event'] = 'boundary_death'
            terminated = True

        self.steps += 1
        truncated = (not terminated) and self.steps >= self.max_steps
        self.episode_reward += reward
        info['passages'] = self.passages
        info['episode_reward'] = self.episode_reward
        return self._obs(), float(reward), bool(terminated), bool(truncated), info


def one_step_validation(db_path, calibration, frame_height=982):
    c = sqlite3.connect(f'file:{db_path}?mode=ro', uri=True)
    rows = c.execute(
        "select attempt_id,timestamp,player_y,velocity,acceleration from frames "
        "where state='playing' and player_y is not null and velocity is not null "
        "order by attempt_id,timestamp").fetchall()
    c.close()
    errs = []
    g = calibration['gravity_px_s2']
    for a, b in zip(rows, rows[1:]):
        if a[0] != b[0]:
            continue
        dt = b[1] - a[1]
        if not .05 <= dt <= .3:
            continue
        pred = a[2] + a[3] * dt + .5 * g * dt * dt
        errs.append(abs(pred - b[2]))
    return {
        'samples': len(errs),
        'median_abs_position_error_px': statistics.median(errs) if errs else None,
        'p90_abs_position_error_px': float(np.percentile(errs, 90)) if errs else None,
        'note': 'One-step constant-gravity residual on logged frames; predictor omits tap impulse '
                'timing, game speed changes, and collision effects.',
    }
