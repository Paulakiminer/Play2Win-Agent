"""Frame-by-frame visual observations for Play2Win's current display."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import cv2
import numpy as np


class ScreenState(str, Enum):
    UNKNOWN = "unknown"
    MENU = "menu"
    COUNTDOWN = "countdown"
    PLAYING = "playing"
    FAILED_PROMPT = "failed_prompt"
    GAME_OVER = "game_over"
    REVIVE = "revive"
    AD = "advertisement"
    POPUP = "popup"
    LOADING = "loading"


@dataclass
class Orb:
    x: float
    y: float
    kind: str
    radius: float
    confidence: float
    track_id: int | None = None


@dataclass
class Scene:
    state: ScreenState = ScreenState.UNKNOWN
    player: tuple[float, float] | None = None
    player_box: tuple[int, int, int, int] | None = None
    orientation: float | None = None
    obstacles: list[tuple[int, int, int, int]] = field(default_factory=list)
    gap: tuple[float, float] | None = None
    next_obstacle_x: float | None = None
    obstacle_speed: float | None = None
    orbs: list[Orb] = field(default_factory=list)
    shields: int | None = None
    blue_progress: float | None = None
    power_active: bool | None = None
    score: int | None = None
    close_button: tuple[float, float] | None = None
    popup_kind: str | None = None
    popup_text: str = ""
    popup_button: tuple[float, float] | None = None
    confidence: float = 0.0
    debug: dict = field(default_factory=dict)


class Vision:
    """HSV/contour vision calibrated against the connected phone's Ranked mode."""

    def __init__(self):
        self.previous_state = ScreenState.UNKNOWN
        self.state_streak = 0
        self.last_player: tuple[float, float] | None = None
        self.last_player_time = 0.0
        self.frame_index = 0
        self.cached_close = None
        self.last_close_check = 0
        self.previous_wall_x: float | None = None
        self.previous_wall_time: float | None = None
        self.smooth_wall_speed: float | None = None
        self.last_gap: tuple[float, float] | None = None
        self.last_gap_time = 0.0
        self._orb_tracks: dict[int, tuple[str,float,float,float]] = {}
        self._next_orb_track_id = 1

    @staticmethod
    def _has_pause_button(hsv: np.ndarray) -> bool:
        """Detect the bright orange gameplay pause square in the top-left HUD."""
        h, w = hsv.shape[:2]
        roi = hsv[int(h * .085):int(h * .155), int(w * .015):int(w * .12)]
        if roi.size == 0:
            return False
        orange = cv2.inRange(roi, np.array([8, 110, 120], np.uint8), np.array([28, 255, 255], np.uint8))
        return float(np.count_nonzero(orange)) / max(1, orange.size) >= 0.04

    def _bright_button(self, hsv: np.ndarray, y0: float, y1: float, hue_low: int, hue_high: int) -> bool:
        h, w = hsv.shape[:2]
        x0, x1 = int(w * .18), int(w * .82)
        roi = hsv[int(h * y0):int(h * y1), x0:x1]
        mask = cv2.inRange(roi, np.array([hue_low, 70, 85], np.uint8), np.array([hue_high, 255, 255], np.uint8))
        count, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        for i in range(1, count):
            _, _, bw, bh, area = stats[i]
            if bw >= w * .34 and bh >= h * .025 and bw >= bh * 2.8 and area >= w * h * .012:
                return True
        return False

    @staticmethod
    def _wide_violet_button(hsv: np.ndarray, x0: float, x1: float, y0: float, y1: float) -> bool:
        h, w = hsv.shape[:2]
        roi = hsv[int(h * y0):int(h * y1), int(w * x0):int(w * x1)]
        mask = cv2.inRange(roi, np.array([130, 70, 90], np.uint8), np.array([175, 255, 255], np.uint8))
        n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        return any(
            stats[i, cv2.CC_STAT_WIDTH] >= w * .42
            and stats[i, cv2.CC_STAT_HEIGHT] >= h * .035
            and stats[i, cv2.CC_STAT_WIDTH] >= stats[i, cv2.CC_STAT_HEIGHT] * 2.5
            and stats[i, cv2.CC_STAT_AREA] >= w * h * .006
            for i in range(1, n)
        )

    @staticmethod
    def _wide_blue_button(hsv: np.ndarray, x0: float, x1: float, y0: float, y1: float,
                          min_width: float, min_height: float) -> bool:
        h, w = hsv.shape[:2]
        roi = hsv[int(h * y0):int(h * y1), int(w * x0):int(w * x1)]
        mask = cv2.inRange(roi, np.array([85, 75, 95], np.uint8), np.array([132, 255, 255], np.uint8))
        n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        for i in range(1, n):
            _, _, bw, bh, area = stats[i]
            if bw >= w * min_width and bh >= h * min_height and bw >= bh * 2.7 and area >= w * h * .004:
                return True
        return False

    def classify(self, frame: np.ndarray, hsv: np.ndarray | None = None,
                 pause_visible: bool | None = None) -> tuple[ScreenState, float]:
        h, w = frame.shape[:2]
        hsv = hsv if hsv is not None else cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        if pause_visible is None:
            pause_visible = self._has_pause_button(hsv)
        white = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        center = white[int(h * .46):int(h * .61), int(w * .06):int(w * .94)]
        failed_text = np.count_nonzero(center > 205) / max(1, center.size)
        retry_blue = self._wide_blue_button(hsv, .06, .46, .50, .63, .22, .022)
        revive_purple = self._wide_violet_button(hsv, .14, .86, .52, .64)
        skull_roi = white[int(h * .37):int(h * .48), int(w * .39):int(w * .61)]
        revive_skull = np.count_nonzero(skull_roi > 205) / max(1, skull_roi.size) > .10
        banner = white[int(h * .44):int(h * .60), int(w * .08):int(w * .92)]
        row_hits = np.count_nonzero(banner > 205, axis=1)
        failure_banner = np.count_nonzero(row_hits > w * .14) >= 10 and np.max(row_hits, initial=0) > w * .22
        countdown_roi = white[int(h * .38):int(h * .64), int(w * .3):int(w * .7)]
        white_fraction = np.count_nonzero(countdown_roi > 220) / max(1, countdown_roi.size)

        if pause_visible:
            # The gameplay pause button is never present on menus, revive, or result cards.
            if white_fraction > .12:
                state, confidence = ScreenState.COUNTDOWN, .72
            else:
                state, confidence = ScreenState.PLAYING, .90
        elif revive_purple and revive_skull:
            state, confidence = ScreenState.REVIVE, .88
        elif retry_blue:
            state, confidence = ScreenState.GAME_OVER, min(.99, .75 + failed_text * 2)
        elif self._bright_button(hsv, .72, .88, 85, 115):
            state, confidence = ScreenState.MENU, .86
        elif white_fraction > .035:
            state, confidence = ScreenState.COUNTDOWN, .68
        elif failed_text > .075 or failure_banner:
            state, confidence = ScreenState.FAILED_PROMPT, min(.99, .65 + failed_text * 3)
        else:
            # Check for purple "GO! GET READY!" banner before the craft spawns.
            go_roi = hsv[int(h * .40):int(h * .65), int(w * .20):int(w * .80)]
            go_purple = cv2.inRange(go_roi, np.array([128, 70, 70], np.uint8), np.array([165, 255, 255], np.uint8))
            # The Ranked "GET READY" screen and its large purple 3/2/1
            # countdown cover only about 1–2% of this region at the live
            # capture size. The former 3% threshold misclassified them as
            # PLAYING and opened attempts on the menu character. Active play
            # is positively identified above by its orange pause control.
            if np.count_nonzero(go_purple) / max(1, go_purple.size) > .01:
                state, confidence = ScreenState.COUNTDOWN, .66
            else:
                # Do not promote an ambiguous background or the centered menu
                # ship to live play. The game exposes its orange pause control
                # during actual Ranked gameplay; until that positive cue (or a
                # recognized countdown/menu state) appears, keep the frame
                # non-actionable so the agent cannot spend taps on the intro.
                state, confidence = ScreenState.UNKNOWN, .35

        self.frame_index += 1
        if not pause_visible:
            if self.frame_index - self.last_close_check >= 12:
                self.cached_close = self.detect_close_button(frame)
                self.last_close_check = self.frame_index
            if state == ScreenState.PLAYING and self.cached_close and failed_text < .02:
                state, confidence = ScreenState.AD, .65

        if state == self.previous_state:
            self.state_streak += 1
        else:
            self.previous_state, self.state_streak = state, 1
        if state in (ScreenState.MENU, ScreenState.COUNTDOWN) and self.state_streak < 2:
            return ScreenState.UNKNOWN, confidence * .5
        return state, confidence

    @staticmethod
    def detect_close_button(frame: np.ndarray) -> tuple[float, float] | None:
        """Only recognize an X-shaped close control at the top-right of an ad."""
        h, w = frame.shape[:2]
        x0, y0 = int(w * .84), int(h * .015)
        x1, y1 = int(w * .995), int(h * .16)
        roi = frame[y0:y1, x0:x1]
        if roi.size == 0:
            return None
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 80, 180)
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=8,
                                minLineLength=max(5, int(min(roi.shape[:2]) * .12)), maxLineGap=3)
        if lines is None:
            return None
        pos, neg = [], []
        for line in np.asarray(lines).reshape(-1, 4):
            x1l, y1l, x2l, y2l = map(int, line)
            dx, dy = x2l - x1l, y2l - y1l
            if not dx:
                continue
            slope = dy / dx
            length = (dx * dx + dy * dy) ** .5
            if slope > .55:
                pos.append((x1l, y1l, x2l, y2l, length))
            elif slope < -.55:
                neg.append((x1l, y1l, x2l, y2l, length))
        for a in pos:
            for b in neg:
                ax, ay = (a[0] + a[2]) / 2, (a[1] + a[3]) / 2
                bx, by = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
                if abs(ax - bx) < roi.shape[1] * .18 and abs(ay - by) < roi.shape[0] * .2:
                    return ((x0 + (ax + bx) / 2) / w, (y0 + (ay + by) / 2) / h)
        return None

    @staticmethod
    def _build_wall_masks(hsv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (wall_mask, tall_pillar_mask) separating walls from compact craft pixels."""
        h, w = hsv.shape[:2]
        wall_purple = cv2.inRange(hsv, np.array([122, 55, 60], np.uint8), np.array([176, 255, 255], np.uint8))
        wall_blue = cv2.inRange(hsv, np.array([95, 85, 95], np.uint8), np.array([132, 255, 255], np.uint8))
        wall = cv2.bitwise_or(wall_purple, wall_blue)
        wall[:int(h * .04)] = 0
        wall[int(h * .96):] = 0
        # Identify only tall vertical pillar blocks so a craft inside a gap is not erased.
        n, labels, stats, _ = cv2.connectedComponentsWithStats(wall)
        min_ph = int(h * .10)
        min_pw = max(4, int(w * .012))
        # Find external contours instead of building a full-frame boolean mask
        # once per connected component. The component loop was the largest
        # repeatable CV cost in profiling (about 7 ms per 442x982 game frame).
        contours, _ = cv2.findContours(wall, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        pillar_mask = np.zeros_like(wall)
        selected = []
        for contour in contours:
            _, _, bw, bh = cv2.boundingRect(contour)
            if bh >= min_ph and bw >= min_pw:
                selected.append(contour)
        if selected:
            cv2.drawContours(pillar_mask, selected, -1, 255, cv2.FILLED)
            pillar_mask = cv2.dilate(pillar_mask, np.ones((5, 5), np.uint8))
        return wall, pillar_mask

    def _assign_orb_tracks(self,orbs:list[Orb],width:int,height:int,now:float)->None:
        """Assign stable short-lived IDs to same-color detections across frames."""
        live={tid:t for tid,t in self._orb_tracks.items() if now-t[3] <= .65}
        used=set()
        for orb in orbs:
            candidates=[]
            for tid,(kind,tx,ty,seen_at) in live.items():
                if tid in used or kind!=orb.kind:
                    continue
                dt=max(0.0,now-seen_at)
                predicted_x=tx-(self.smooth_wall_speed or 0.0)*dt
                distance=((orb.x-predicted_x)**2+(orb.y-ty)**2)**.5
                if distance <= max(width*.14,height*.10):
                    candidates.append((distance,tid))
            if candidates:
                _,orb.track_id=min(candidates)
                used.add(orb.track_id)
            else:
                orb.track_id=self._next_orb_track_id
                self._next_orb_track_id+=1
            live[orb.track_id]=(orb.kind,float(orb.x),float(orb.y),now)
        self._orb_tracks=live

    def observe(self, frame: np.ndarray) -> Scene:
        h, w = frame.shape[:2]
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        pause_visible = self._has_pause_button(hsv)
        state, state_conf = self.classify(frame, hsv, pause_visible=pause_visible)
        scene = Scene(state=state, confidence=state_conf)
        scene.close_button = self.detect_close_button(frame) if state == ScreenState.AD else None
        if state not in (ScreenState.PLAYING, ScreenState.COUNTDOWN):
            if state in (ScreenState.MENU, ScreenState.GAME_OVER, ScreenState.REVIVE, ScreenState.FAILED_PROMPT):
                self.last_player = None
                self.last_gap = None
                self.previous_wall_x = None
                self.smooth_wall_speed = None
            return scene

        wall, pillar_mask = self._build_wall_masks(hsv)

        # A phone screenshot and the verified 1,519-point run both place the
        # ship near x=.25 of the game viewport. The old broad x search admitted
        # unrelated magenta effects as the player (recorded x=4..254 in a
        # 442px frame); keep x near the measured lane. Search the full play
        # height so a falling ship remains visible to the rescue controller.
        if state == ScreenState.PLAYING or pause_visible:
            # Search to the visible bottom edge. The old .95 cutoff lost a
            # falling craft before it reached the controller's lower-boundary
            # guard, which could leave automation waiting without tapping.
            y0, y1 = int(h * .02), int(h * .995)
            x0, x1 = 0, int(w * .42)
            game_hsv = hsv[y0:y1, x0:x1]
            pink = cv2.inRange(game_hsv, np.array([142, 55, 70], np.uint8), np.array([179, 255, 255], np.uint8))
            pink = cv2.bitwise_and(pink, cv2.bitwise_not(pillar_mask[y0:y1, x0:x1]))
            pink = cv2.morphologyEx(pink, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))
            contours, _ = cv2.findContours(pink, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        else:
            contours = []
            y0 = int(h * .06)
            x0 = int(w * .15)

        candidates = []
        now_tick = cv2.getTickCount() / cv2.getTickFrequency()
        target_cx = w * 0.249
        for c in contours:
            area = cv2.contourArea(c)
            bx, by, bw, bh = cv2.boundingRect(c)
            cx = x0 + bx + bw / 2
            cy = y0 + by + bh / 2
            x_low = max(w * .16, (self.last_player[0] - w * .10) if self.last_player else w * .16)
            x_high = min(w * .34, (self.last_player[0] + w * .10) if self.last_player else w * .34)
            if (area >= max(12, w * h * .000025)
                    and bw >= max(4, int(w * .014)) and bh >= 2
                    and bw <= w * .16 and bh <= h * .06
                    and x_low <= cx <= x_high):
                y_continuity = 0.0 if self.last_player is None else abs(cy - self.last_player[1]) * 0.25
                x_continuity = 0.0 if self.last_player is None else abs(cx - self.last_player[0]) * 1.5
                score = area - abs(cx - target_cx) * 3.0 - x_continuity - y_continuity
                candidates.append((score, cx, cy, x0 + bx, y0 + by, bw, bh, area))

        if candidates:
            _, px, py, bx, by, bw, bh, area = max(candidates)
            scene.player = (float(px), float(py))
            scene.player_box = (int(bx), int(by), int(bw), int(bh))
            scene.confidence = max(scene.confidence, min(.98, .65 + area / 3000))
            self.last_player = scene.player
            self.last_player_time = now_tick
            local = hsv[max(0, int(py - bh)):min(h, int(py + bh)), max(0, int(px - bw)):min(w, int(px + bw))]
            if local.size:
                ys, xs = np.where(cv2.inRange(local, np.array([140, 65, 75], np.uint8), np.array([179, 255, 255], np.uint8)) > 0)
                if len(xs) > 3:
                    scene.orientation = float(np.degrees(np.arctan2(np.cov(xs, ys)[0, 1], np.var(xs) + 1e-6)))
        elif state == ScreenState.PLAYING:
            # Keep the live-game state and explicitly report the missing
            # detection. Reusing the previous y (or inventing a center y)
            # makes physics stale precisely when the craft is near a boundary.
            # The controller can extrapolate briefly from the last measured
            # motion and decide whether an emergency tap is warranted.
            scene.debug["player_detection_lost"] = True
            scene.debug["player_detection_age_s"] = max(0.0, now_tick - self.last_player_time) if self.last_player else None
            scene.confidence = min(scene.confidence, .40)

        # Ranked collectibles (green shield shards, blue warp shards).
        if state == ScreenState.PLAYING:
            y_offset = int(h * .12)
            field_hsv = hsv[y_offset:int(h * .92), :int(w * .90)]
            for name, lo, hi in (("green", [35, 75, 105], [78, 255, 255]),
                                 ("blue", [78, 75, 105], [112, 255, 255])):
                mask = cv2.inRange(field_hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
                mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
                n, _, stats, centers = cv2.connectedComponentsWithStats(mask)
                shards = []
                for i in range(1, n):
                    sx, sy, sbw, sbh, area = map(int, stats[i])
                    if 10 <= area <= 350 and 3 <= sbw <= 24 and 3 <= sbh <= 24:
                        shards.append((float(centers[i, 0]), float(centers[i, 1] + y_offset), area))
                parents = list(range(len(shards)))

                def find(idx):
                    while parents[idx] != idx:
                        parents[idx] = parents[parents[idx]]
                        idx = parents[idx]
                    return idx

                for i, (ax, ay, _) in enumerate(shards):
                    for j in range(i + 1, len(shards)):
                        bx_s, by_s, _ = shards[j]
                        if (ax - bx_s) ** 2 + (ay - by_s) ** 2 <= 32 ** 2:
                            ri, rj = find(i), find(j)
                            if ri != rj:
                                parents[rj] = ri
                groups = {}
                for i, shard in enumerate(shards):
                    groups.setdefault(find(i), []).append(shard)
                for group in groups.values():
                    if len(group) < 3:
                        continue
                    xs = [p[0] for p in group]
                    ys = [p[1] for p in group]
                    gbw = max(xs) - min(xs)
                    gbh = max(ys) - min(ys)
                    if not (14 <= gbw <= 64 and 14 <= gbh <= 64 and .50 <= gbw / max(1, gbh) <= 1.9):
                        continue
                    cx = float(sum(xs) / len(xs))
                    cy = float(sum(ys) / len(ys))
                    if cy < h * .20 or cy > h * .90:
                        continue
                    if scene.player:
                        distance = ((cx - scene.player[0]) ** 2 + (cy - scene.player[1]) ** 2) ** .5
                        aura_radius = w * (.13 if name == "blue" else .04)
                        if distance < aura_radius:
                            continue
                    confidence = min(1.0, len(group) / 4)
                    scene.orbs.append(Orb(cx, cy, name, float(max(gbw, gbh) / 2), confidence))

        # IDs allow HUD-confirmed pickup events to name the orb track.
        self._assign_orb_tracks(scene.orbs,w,h,now_tick)

        # Two green charge lamps in the upper-left HUD are the shield counter.
        if state == ScreenState.PLAYING:
            hud = hsv[int(h * .12):int(h * .19), int(w * .13):int(w * .27)]
            mask = cv2.inRange(hud, np.array([35, 55, 55], np.uint8), np.array([95, 255, 255], np.uint8))
            n, _, stats, centers = cv2.connectedComponentsWithStats(mask)
            lamps = []
            for i in range(1, n):
                lx, ly, lbw, lbh, area = map(int, stats[i])
                cx, cy = centers[i]
                if area >= max(6, w * h * .000010) and .60 <= lbw / max(1, lbh) <= 1.6 and .15 * w <= w * .13 + cx <= .26 * w:
                    lamps.append((cx, cy))
            scene.shields = min(2, len(lamps))

        # Obstacle & gap extraction: track every pillar whose trailing edge hasn't cleared the craft yet.
        if scene.player and state == ScreenState.PLAYING:
            column_hits = np.count_nonzero(pillar_mask, axis=0) > h * .14
            edges = np.diff(np.r_[False, column_hits, False].astype(np.int8))
            all_xgroups = [
                (int(a), int(b))
                for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))
                if b - a >= max(4, int(w * .010))
            ]
            clear_x = scene.player[0] - w * .015
            xgroups = [(a, b) for a, b in all_xgroups if b >= clear_x]
            if xgroups:
                x, bx = min(xgroups, key=lambda g: g[0])
                strip = wall[:, x:bx]
                row_load = np.count_nonzero(strip, axis=1) if strip.size else np.zeros(h)
                occupied = row_load > max(1, int((bx - x) * .28))
                row_edges = np.diff(np.r_[False, occupied, False].astype(np.int8))
                runs = [
                    (int(a), int(b))
                    for a, b in zip(np.flatnonzero(row_edges == 1), np.flatnonzero(row_edges == -1))
                    if b - a > h * .025
                ]
                scene.next_obstacle_x = float(x)
                scene.debug["next_obstacle_right"] = float(bx)
                if self.previous_wall_x is not None and self.previous_wall_time is not None:
                    dt = now_tick - self.previous_wall_time
                    if .01 < dt < .5 and self.previous_wall_x >= x:
                        inst_speed = (self.previous_wall_x - x) / dt
                        if 40.0 <= inst_speed <= 1200.0:
                            self.smooth_wall_speed = (
                                inst_speed if self.smooth_wall_speed is None
                                else .70 * self.smooth_wall_speed + .30 * inst_speed
                            )
                scene.obstacle_speed = self.smooth_wall_speed
                self.previous_wall_x = float(x)
                self.previous_wall_time = now_tick
                scene.debug["candidate_wall"] = (x, runs)
                for a, b in runs:
                    scene.obstacles.append((x, a, bx - x, b - a))
                if len(runs) >= 2:
                    lower, upper = max(zip(runs, runs[1:]), key=lambda pair: pair[1][0] - pair[0][1])
                    if upper[0] > lower[1]:
                        scene.gap = (lower[1] / h, upper[0] / h)
                elif len(runs) == 1:
                    a, b = runs[0]
                    if a <= h * .12 and (1.0 - b / h) >= .10:
                        scene.gap = (b / h, 1.0)
                    elif b >= h * .88 and (a / h) >= .10:
                        scene.gap = (0.0, a / h)
                if scene.gap is not None:
                    self.last_gap = scene.gap
                    self.last_gap_time = now_tick

        if (scene.gap is None and self.last_gap is not None and state == ScreenState.PLAYING
                and now_tick - self.last_gap_time < .45):
            scene.gap = self.last_gap
            if scene.obstacle_speed is None and self.smooth_wall_speed is not None:
                scene.obstacle_speed = self.smooth_wall_speed

        scene.blue_progress = None
        scene.power_active = None
        if state == ScreenState.PLAYING:
            hud = hsv[int(h * .14):int(h * .21), int(w * .14):int(w * .39)]
            bar = cv2.inRange(hud, np.array([76, 75, 85], np.uint8), np.array([112, 255, 255], np.uint8))
            components, _, stats, _ = cv2.connectedComponentsWithStats(bar)
            bars = [
                stats[i] for i in range(1, components)
                if stats[i, cv2.CC_STAT_WIDTH] > w * .035
                and stats[i, cv2.CC_STAT_WIDTH] > stats[i, cv2.CC_STAT_HEIGHT] * 3
            ]
            if bars:
                b = max(bars, key=lambda q: q[cv2.CC_STAT_WIDTH])
                scene.blue_progress = float(min(1.0, b[cv2.CC_STAT_WIDTH] / (w * .19)))
                if scene.blue_progress >= .98:
                    scene.power_active = True
        return scene

    def annotate(self, frame: np.ndarray, scene: Scene, predicted=None) -> np.ndarray:
        out = frame.copy()
        if scene.player_box:
            x, y, bw, bh = scene.player_box
            cv2.rectangle(out, (x, y), (x + bw, y + bh), (0, 255, 255), 2)
            cv2.circle(out, tuple(map(int, scene.player)), 5, (0, 255, 255), -1)
        elif scene.player:
            cv2.circle(out, tuple(map(int, scene.player)), 5, (0, 255, 255), -1)
        for x, y, bw, bh in scene.obstacles:
            cv2.rectangle(out, (x, y), (x + bw, y + bh), (255, 0, 255), 3)
        if scene.gap:
            top, bottom = map(lambda q: int(q * out.shape[0]), scene.gap)
            cv2.rectangle(out, (0, top), (out.shape[1] - 1, bottom), (40, 210, 40), 2)
        for orb in scene.orbs:
            color = (0, 255, 0) if orb.kind == "green" else (255, 100, 0)
            cv2.circle(out, (int(orb.x), int(orb.y)), int(orb.radius), color, 2)
        if predicted and scene.player:
            px = int(scene.player[0])
            pts = np.array([(px, int(y)) for y in predicted], np.int32).reshape((-1, 1, 2))
            cv2.polylines(out, [pts], False, (0, 255, 255), 2)
        cv2.putText(out, f"{scene.state.value} | player={scene.player} | shields={scene.shields}",
                    (14, 28), cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 255), 2)
        return out
