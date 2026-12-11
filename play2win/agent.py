"""Autonomous runtime: observation, prediction, action, attempt lifecycle and recovery."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from logging.handlers import RotatingFileHandler
import queue
import threading
import time
from pathlib import Path

import cv2

from .capture import ScrcpyCapture
from .controller import PredictiveController
from .device import AndroidDevice
from .physics import PhysicsModel
from .ocr import ScoreReader
from .popups import PopupMonitor
from .storage import AttemptStore
from .vision import Scene, ScreenState, Vision
from .rl import PolicyWrapper, active_checkpoint, ai_status, scene_observation


ROOT=Path(__file__).resolve().parents[1]


def make_logger():
    logger=logging.getLogger("play2win")
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        (ROOT/"logs").mkdir(parents=True,exist_ok=True)
        handler=RotatingFileHandler(ROOT/"logs"/"play2win.log",maxBytes=2_000_000,backupCount=3,encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logger.addHandler(handler)
        logger.addHandler(logging.StreamHandler())
    return logger


class AgentRunner:
    def __init__(self, config: dict):
        # Bound OpenCV worker count; this Windows host benchmarks faster at two
        # workers than its default eight when capture and OCR run concurrently.
        cv2.setNumThreads(2)
        self.config=config
        self.logger=make_logger()
        self.store=AttemptStore(ROOT/config.get("database", "data/play2win.sqlite3"))
        # Keep the since-program-start score window stable across dashboard
        # restarts and UI updates; initialize it only on a fresh database.
        if self.store.get_setting("program_started_at") is None:
            self.store.set_setting("program_started_at", time.time())
        self.device=AndroidDevice(config,self.log)
        self._input_executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix="play2win-adb-input")
        self._image_executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix="play2win-image-writer")
        self._input_future=None
        self._image_future=None
        self._input_busy_logged_at=0.0
        self.physics=PhysicsModel()
        saved=self.store.get_setting("controller",{}) or {}
        self.controller=PredictiveController(self.physics)
        self.learned_policy=None
        self.learned_policy_path=None
        self.learned_policy_name='Heuristic baseline (no checkpoint configured)'
        self._ai_cache={}; self._ai_cache_at=0.0
        self.reload_policy()
        for key in ("target_y","safety_margin","tap_cooldown","max_taps_per_second","horizon_s","orb_risk_budget"):
            if key in saved:
                setattr(self.controller.params,key,saved[key])
        self.controller.params.target_y=float(config.get("ranked_target_y",.52))
        self.controller.params.safety_margin=float(config.get("ranked_safety_margin",.045))
        self.controller.params.tap_cooldown=max(.09,min(.16,float(self.controller.params.tap_cooldown)))
        self.controller.params.max_taps_per_second=max(8.0,float(self.controller.params.max_taps_per_second))
        self.vision=Vision()
        self.score_reader=ScoreReader()
        self.popup_monitor=PopupMonitor(ScoreReader())
        self.capture=None
        self.worker=None
        self.stop_event=threading.Event()
        self.pause_event=threading.Event()
        self.updates=queue.Queue(maxsize=2)
        self.running=False
        self.attempt_id=None
        self.attempt_started=0.0
        self.attempt_max_speed=0.0
        self.attempt_taps=0
        self.frames=0
        self.frame_rate=0.0
        self.capture_age_ms=0.0
        self.processing_ms=0.0
        self.last_store=0.0
        self.current_scene=None
        self.current_decision=None
        self.auto_restart=bool(config.get("auto_restart",True))
        self.runtime_mode=config.get('runtime_mode','observation')
        self.automation_allowed=bool(config.get('ranked_automation_permitted',False)) and bool(config.get('ranked_rules_authorize_automation',False)) and config.get('game_mode')=='ranked' and self.runtime_mode in ('automation','ai')
        self.debug=bool(config.get("debug_overlay",True))
        self.completed=0
        self.status="Stopped"
        self._menu_tapped=False
        self._menu_tap_at=0.0
        self._restart_due=0.0
        self._next_attempt_at=0.0
        self._restart_in_progress=False
        self._restart_timeout=0.0
        self._last_frame_ts=None
        self._last_player_y=None
        self._last_state=ScreenState.UNKNOWN
        self._last_event_at=0.0
        self._unknown_since=None
        self._stats_cache={"attempts":0,"best_score":0,"average_score":0,"best_duration":0,"last_score":None}
        self._stats_updated=0.0
        self.manual_restart_event=threading.Event()
        self._last_revive_tap=0.0
        self._last_failed_tap=0.0
        self._last_ad_restart=0.0
        self._last_popup_tap=0.0
        self._popup_taps=0
        self._popup_last_seen=0.0
        self._last_popup_signature=None
        self._ad_since=None
        self._last_raw_frame=None
        self.green_orbs=0; self.blue_orbs=0; self.shields_used=0; self.collisions=0; self.successful_passages=0
        self._prev_shields=None; self._prev_blue_progress=None; self._prev_wall_x=None
        self._shield_candidate=None; self._shield_candidate_count=0; self._stable_shields=None

    def log(self,message,*args):
        self.logger.info(message,*args)
        self._publish({"log":message % args if args else message})

    def _submit_touch(self,x:float,y:float)->bool:
        """Keep synchronous ADB round trips off the real-time perception loop."""
        future=self._input_future
        if future is not None and not future.done():
            now=time.monotonic()
            if now-self._input_busy_logged_at>5:
                self._input_busy_logged_at=now
                self.log("ADB input worker busy; skipped a duplicate tap to preserve frame cadence")
            return False
        if future is not None:
            try: future.result()
            except Exception as exc: self.log("Previous ADB tap failed: %s",exc)
        self._input_future=self._input_executor.submit(self.device.touch,x,y)
        return True

    def _publish(self,update:dict):
        # A hidden dashboard preview should not enqueue video frames or force
        # the Tk side to resize/encode them. Capture and perception continue.
        if not getattr(self,"show_video_preview",True) and "frame" in update:
            update={key:value for key,value in update.items() if key!="frame"}
        now=time.monotonic()
        # Avoid full-table observation statistics scans in the real-time loop.
        # The dashboard can tolerate a five-second metrics refresh; the frame,
        # perception and control path cannot tolerate repeated SQLite scans.
        if hasattr(self,"store") and now-self._stats_updated>5.0:
            self._stats_cache=self.store.stats(); self._stats_updated=now
            self._collection_cache=self.store.observation_stats()
        if now-self._ai_cache_at>5.0:
            self._ai_cache=ai_status(); self._ai_cache_at=now
        update.update({"status":self.status,"stats":self._stats_cache,
                       "fps":self.frame_rate,"capture_age_ms":self.capture_age_ms,
                       "processing_ms":self.processing_ms,
                       "real_observations":self.frames,
                       "collection":getattr(self,"_collection_cache",{}),
                       "observation_only":not self.automation_allowed,
                       "state":self.current_scene.state.value if self.current_scene else "starting",
                       "player":self.current_scene.player if self.current_scene else None,
                       "current_score":self.current_scene.score if self.current_scene and self.current_scene.score is not None else None,
                       "velocity":self.physics.state.velocity,"shields":self.current_scene.shields if self.current_scene else None,
                       "risk":self.current_decision.risk if self.current_decision else None,
                       "decision":self.current_decision.reason if self.current_decision else "",
                       "attempt_seconds":(time.perf_counter()-self.attempt_started) if self.attempt_id else 0.0,
                       "passages":self.successful_passages,
                       "device":(f'{self.device.info.model} {self.device.info.resolution[0]}x{self.device.info.resolution[1]}'
                                 if self.device.info else None),
                       "policy":self.learned_policy_name,
                       "policy_checkpoint":self.learned_policy_path,
                       "transitions_collected":self.store.transition_count(),
                       "ai_status":self._ai_cache,
                       "attempt":self.completed+1 if self.running else self.completed})
        try:
            self.updates.put_nowait(update)
        except queue.Full:
            try: self.updates.get_nowait()
            except queue.Empty: pass
            try: self.updates.put_nowait(update)
            except queue.Full: pass

    def drain_updates(self):
        out=[]
        while True:
            try: out.append(self.updates.get_nowait())
            except queue.Empty: return out

    def start(self):
        if self.running:
            if self.pause_event.is_set():
                self.pause_event.clear()
                self.status="Reconnecting to game"
                self.log("Automation resumed")
            return
        if self.runtime_mode=='ai' and not self.learned_policy:
            # Never silently fall back to the heuristic while claiming AI is active.
            self.status='AI mode refused: no policy checkpoint'
            self.log('AI mode refused: load or train a checkpoint first (heuristic would not be the AI)')
            self._publish({})
            return
        self.stop_event.clear(); self.pause_event.clear()
        self.worker=threading.Thread(target=self._run,name="play2win-agent",daemon=True)
        self.running=True; self.status="Connecting"; self.worker.start()

    def pause(self):
        if self.pause_event.is_set():
            self.pause_event.clear(); self.status="Running"; self.log("Automation resumed")
        else:
            self.pause_event.set(); self.status="Paused"; self.log("Automation paused")

    def stop(self):
        self.stop_event.set(); self.pause_event.clear()
        self.status="Stopping"

    def set_auto_restart(self,enabled:bool):
        self.auto_restart=enabled
        self.config["auto_restart"]=enabled
        self.store.set_setting("auto_restart",enabled)

    def reload_policy(self):
        """Load the promoted checkpoint, or the explicitly configured one."""
        path=self.config.get('active_policy_checkpoint') or active_checkpoint()
        if not path:
            self.learned_policy=None; self.learned_policy_path=None
            self.learned_policy_name='Heuristic baseline (no active checkpoint)'
            return False
        try:
            self.learned_policy=PolicyWrapper.load(path,device='cpu')
            self.learned_policy_path=str(path)
            self.learned_policy_name=f'{self.learned_policy.algorithm} ({self.learned_policy.version})'
            self.logger.info('Loaded gameplay policy: %s',path)
            return True
        except Exception as exc:
            self.learned_policy=None; self.learned_policy_path=None
            self.learned_policy_name='Heuristic baseline (checkpoint load failed)'
            self.logger.exception('Policy load failed; heuristic stays active: %s',exc)
            return False

    def set_runtime_mode(self,mode:str):
        if mode not in ('observation','automation','ai'):raise ValueError(f'Unsupported runtime mode: {mode}')
        self.runtime_mode=mode; self.config['runtime_mode']=mode
        self.automation_allowed=bool(self.config.get('ranked_automation_permitted',False)) and bool(self.config.get('ranked_rules_authorize_automation',False)) and self.config.get('game_mode')=='ranked' and mode in ('automation','ai')
        if mode=='ai' and not self.learned_policy:
            self.status='AI selected but no checkpoint is loaded'
            self.log('AI mode selected without a policy checkpoint; gameplay input will not start')
        elif mode in ('automation','ai') and not self.automation_allowed:
            self.status='Automation selected but disabled: Ranked permission not configured'
            self.log('Automation mode selected; Ranked input remains disabled by permission gate')
        else:self.status='Observation only' if mode=='observation' else ('AI policy active' if mode=='ai' else 'Automation mode active')

    def request_restart(self):
        self.manual_restart_event.set()

    def _start_capture(self):
        self.capture=ScrcpyCapture(self.config,self.device,self.log)
        self.capture.start()

    def _open_attempt(self):
        if self.attempt_id is None:
            if self.learned_policy: self.learned_policy.reset()
            self.attempt_started=time.perf_counter()
            params=vars(self.controller.params).copy()
            attempt_mode=self.config.get("game_mode","ranked")
            self.attempt_id=self.store.start_attempt(params,attempt_mode)
            self.store.event(self.attempt_id,"attempt_start","ranked_input_disabled_by_authorization_gate" if not self.automation_allowed else "ranked_automated")
            self.attempt_taps=0; self.attempt_max_speed=0.0
            self.green_orbs=0; self.blue_orbs=0; self.shields_used=0; self.collisions=0; self.successful_passages=0
            self._prev_shields=None; self._prev_blue_progress=None; self._prev_wall_x=None; self._current_pillar_counted=False
            self._shield_candidate=None; self._shield_candidate_count=0; self._stable_shields=None
            frame_h=float(self.capture.rect["height"]) if (self.capture and self.capture.rect) else 982.0
            self.physics=PhysicsModel(frame_height=frame_h)
            prior_physics=self.store.get_setting("physics_model",{}) or {}
            g_norm=prior_physics.get("gravity_norm")
            v_tap_norm=prior_physics.get("tap_vel_norm")
            if g_norm is not None and 1.35<=float(g_norm)<=1.95:
                self.physics.gravity_norm=float(g_norm)
                self.physics.gravity=self.physics.gravity_norm*frame_h
            if v_tap_norm is not None and -0.60<=float(v_tap_norm)<=-0.42:
                self.physics.tap_vel_norm=float(v_tap_norm)
                self.physics.tap_impulse=self.physics.tap_vel_norm*frame_h
            self.controller.physics=self.physics
            self.controller.last_tap=0.0
            self.controller.tap_times.clear()
            self.vision=Vision()
            self._menu_tapped=True
            self.log("Attempt %d started",self.attempt_id)

    def _finish_attempt(self,scene,reason="game_over",status="complete"):
        if self.attempt_id is None:
            return
        duration=time.perf_counter()-self.attempt_started
        if duration<2.0:
            self.store.finish_attempt(self.attempt_id,None,duration,self.attempt_max_speed,0,"stale_result",
                                      vars(self.controller.params),status="interrupted")
            self.store.event(self.attempt_id,"stale_result_ignored",f"duration={duration:.2f}s")
            self.log("Ignored stale result screen after %.2fs",duration)
            self.attempt_id=None; self._menu_tapped=False
            return
        score=None
        score_verified=False
        score_source=None
        result_image_path=None
        result_frames=[]
        if reason=="game_over" and self._last_raw_frame is not None:
            # Wait for the score card to settle, then take several independent
            # readings. Windows OCR misses this display font on a fair share of
            # frames, so the vote runs over the frames that could be read: three
            # readings still have to agree before a score is counted, but one
            # unreadable sample no longer discards an otherwise clear card.
            time.sleep(.3)
            for _ in range(6):
                try:
                    result_frame,_=self.capture.read()
                    result_frames.append(result_frame)
                    time.sleep(.15)
                except Exception as exc:
                    self.log("Could not sample another result frame: %s",exc)
                    break
            if not result_frames:
                result_frames.append(self._last_raw_frame.copy())
            readings=[self.score_reader.read_ranked_candidate(f) for f in result_frames]
            values=[value for value,_,_ in readings]
            counts=Counter(value for value in values if value is not None)
            if counts:
                ranked=counts.most_common()
                best,best_count=ranked[0]
                runner_up=ranked[1][1] if len(ranked)>1 else 0
                # Three agreeing independent readings, with no competing value
                # read as often. A 2-of-2 split stays unverified rather than
                # being broken by a tie-break guess.
                if best_count>=3 and best_count>runner_up:
                    score=best
                    score_verified=True
                    sources=sorted({source for value,source,_ in readings if value==best})
                    score_source=f"consensus:{best_count}/{len(result_frames)}:"+"+".join(sources)
            read_summary=",".join(f"{value if value is not None else '?'}:{source}" for value,source,_ in readings)
            scene.score=score
            self.store.event(self.attempt_id,"score_audit",f"accepted={score};verified={score_verified};samples={read_summary}")
            self.log("Ranked score audit: %s (verified=%s; samples=%s)",score,score_verified,read_summary)
        elif self._last_raw_frame is not None:
            # Keep a visible frame for completed attempts that ended through a
            # recovery or manual restart too, so no unverified entry is left
            # without evidence merely because the result card was not detected.
            result_frames.append(self._last_raw_frame.copy())
        if result_frames:
            result_dir=ROOT/"data"/"results"
            result_dir.mkdir(parents=True,exist_ok=True)
            image_path=(result_dir/f"attempt_{self.attempt_id}_result.png").resolve()
            if cv2.imwrite(str(image_path),result_frames[-1]):
                result_image_path=str(image_path)
            else:
                self.log("Could not save result screenshot for attempt %d",self.attempt_id)
        params=vars(self.controller.params).copy()
        if reason=="game_over" and self.collisions==0:
            self.collisions=1
        self.store.finish_attempt(self.attempt_id,score,duration,self.attempt_max_speed,self.collisions,reason,params,status=status,
                                  green_orbs=self.green_orbs,blue_orbs=self.blue_orbs,shields_used=self.shields_used,
                                  successful_passages=self.successful_passages,score_verified=score_verified,score_source=score_source,
                                  result_image_path=result_image_path)
        reward=self.controller.learn_after_attempt(duration,score or 0,self.collisions) if status=="complete" else "skipped"
        if status=="complete":
            self.store.set_setting("controller",vars(self.controller.params))
            self.store.set_setting("physics_model",self.physics.report())
        self.store.event(self.attempt_id,"attempt_finished",f"duration={duration:.2f}; score={scene.score}; learning={reward}")
        if reason=="game_over": self.store.event(self.attempt_id,"death","game-over screen detected")
        self.log("Attempt %d ended after %.1fs (score=%s)",self.attempt_id,duration,score)
        if self.learned_policy: self.learned_policy.reset()
        self.completed+=1; self.attempt_id=None; self._menu_tapped=False
        self._next_attempt_at=time.monotonic()+max(0.0,min(60.0,float(self.config.get("attempt_delay_s",1.5))))

    def _restart(self):
        if not self.automation_allowed:
            self.status="Observation only — waiting for manual restart"
            self.log("Observation-only mode: automatic game restart is disabled to avoid interrupting manual play")
            return
        if self._restart_in_progress:
            return
        if self.attempt_id is not None:
            self._finish_attempt(self.current_scene or Scene(state=ScreenState.UNKNOWN),"recovery_restart")
        self._restart_in_progress=True
        self.status="Restarting game"
        self.store.event(None,"restart_started","force-stop and relaunch")
        try:
            self.device.force_stop()
            deadline=time.monotonic()+12
            while time.monotonic()<deadline and self.device.is_running():
                time.sleep(.25)
            if self.device.is_running():
                raise TimeoutError("Package still reports a process after force-stop")
            self.device.launch()
            self._restart_due=time.monotonic()+2
            self._restart_timeout=time.monotonic()+45
            self.log("Game relaunched; waiting for menu to become ready")
        except Exception as exc:
            self.log("Restart error: %s",exc)
            try:
                self.device.reconnect(); self.device.launch()
                self._restart_due=time.monotonic()+3
                self._restart_timeout=time.monotonic()+45
            except Exception as retry_exc:
                self.log("Restart recovery failed: %s",retry_exc)
                self._restart_due=time.monotonic()+5
                self._restart_timeout=time.monotonic()+45

    def _tap_menu(self):
        if not self.automation_allowed:
            self.status="Live observation only — Ranked input is not authorized"
            return
        if self._menu_tapped and time.monotonic()-self._menu_tap_at<5.0:
            return
        if self.completed >= int(self.config.get("max_attempts",0)) > 0:
            self.status="Attempt limit reached"; self.stop_event.set(); return
        # The connected Android display's ranked button is centered at normalized y=.76;
        # this scales with the display size read from ADB at connection time.
        self._submit_touch(.50,float(self.config.get("ranked_button_y",.76)))
        self._menu_tapped=True
        self._menu_tap_at=time.monotonic()
        self.status="Starting Ranked"
        self.log("Selected Ranked")

    def _handle_revive(self):
        # This is the game's visible "No Thanks" choice; never select the ad/revive button.
        if time.monotonic()-self._last_revive_tap>.8:
            self._submit_touch(.50,.64)
            self._last_revive_tap=time.monotonic()
            self.status="Dismissing revive offer"

    def _handle_failed_prompt(self):
        # Move from the mission-failed interstitial to its final score card.
        if time.monotonic()-self._last_failed_tap>.8:
            self._submit_touch(.50,.59)
            self._last_failed_tap=time.monotonic()
            self.status="Opening final score card"

    def _run(self):
        consecutive_errors=0
        try:
            # Startup is intentionally retryable: ADB can be reinitializing, the
            # device can be asleep, or Android can still be showing another app.
            # Never run the controller until Play2Win owns the focused window.
            info=None
            while not self.stop_event.is_set():
                try:
                    info=self.device.connect()
                    self.log("Device ready: %s at %sx%s",info.model,*info.resolution)
                    self.status="Opening Play2Win"
                    self.device.ensure_game_foreground(
                        force_restart=bool(self.config.get("restart_game_on_start",True)) and self.automation_allowed,
                        timeout=float(self.config.get("foreground_timeout_s",30)))
                    break
                except Exception as exc:
                    self.status="Waiting for device unlock" if "locked" in str(exc).lower() else "Recovering Android device startup"
                    self.log("Android device startup will retry: %s",exc)
                    self.stop_event.wait(min(3.0,float(self.config.get("startup_retry_s",2))))
            if self.stop_event.is_set():
                return
            self.log("Play2Win is foreground; starting capture")
            self._start_capture()
            self.status="Running"
            last_stats=time.perf_counter(); frame_window=time.perf_counter(); count=0
            last_foreground_check=0.0
            stage_totals={"capture":0.0,"vision":0.0,"popup":0.0,"store":0.0,"controller":0.0,"publish":0.0}
            stage_samples=0
            while not self.stop_event.is_set():
                if self.pause_event.is_set():
                    time.sleep(.05); continue
                if self.manual_restart_event.is_set():
                    self.manual_restart_event.clear()
                    if self.attempt_id:
                        self._finish_attempt(self.current_scene,"manual_restart")
                    self._restart()
                loop_start=time.perf_counter()
                try:
                    now=time.monotonic()
                    if now-last_foreground_check>=float(self.config.get("foreground_check_s",5.0)):
                        last_foreground_check=now
                        if self.device.foreground_package()!=self.config["package_name"]:
                            self.status="Returning to Play2Win"
                            self.log("Play2Win left foreground; bringing the game back")
                            self.device.ensure_game_foreground(timeout=15)
                            self.status="Running"
                            continue
                    stage_t=time.perf_counter(); frame,ts=self.capture.read()
                    stage_totals["capture"]+=(time.perf_counter()-stage_t)*1000
                    capture_age_s=max(0.0,time.perf_counter()-ts)
                    self.capture_age_ms=capture_age_s*1000.0
                    capture_wall_ts=time.time()-capture_age_s
                    self.frames+=1
                    self._last_raw_frame=frame
                    stage_t=time.perf_counter()
                    scene=self.vision.observe(frame)
                    stage_totals["vision"]+=(time.perf_counter()-stage_t)*1000
                    stage_t=time.perf_counter()
                    popup=self.popup_monitor.observe(frame,scene)
                    stage_totals["popup"]+=(time.perf_counter()-stage_t)*1000
                    if popup:
                        self._popup_last_seen=time.monotonic()
                        scene.state=ScreenState.AD if popup.kind=="advertisement" else ScreenState.POPUP
                        scene.player=None
                        scene.player_box=None
                        scene.orbs=[]
                        scene.gap=None
                        scene.next_obstacle_x=None
                        scene.popup_kind=popup.kind
                        scene.popup_text=popup.text
                        scene.popup_button=popup.button
                    else:
                        # Forget the retry count only once the dialog has really
                        # gone; a single missed OCR pass must not reset backoff.
                        if time.monotonic()-self._popup_last_seen>30.0:
                            self._popup_taps=0
                            self._last_popup_signature=None
                    h,w=frame.shape[:2]
                    if scene.shields is not None:
                        if scene.shields==self._shield_candidate:
                            self._shield_candidate_count+=1
                        else:
                            self._shield_candidate=scene.shields
                            self._shield_candidate_count=1
                        if self._shield_candidate_count>=3:
                            self._stable_shields=self._shield_candidate
                    scene.shields=self._stable_shields
                    # Preserve every captured observation (including menus and
                    # popups); writes are buffered in SQLite for low latency.
                    device_resolution=self.device.info.resolution if self.device.info else (w,h)
                    image_path=None
                    sample_every=max(.2,float(self.config.get("observation_image_interval_s",1.0)))
                    mono=time.monotonic()
                    if mono-getattr(self,"_last_observation_image_at",0)>=sample_every or scene.state!=getattr(self,"_last_observation_image_state",None):
                        # JPEG compression and disk writes can occasionally stall
                        # the real-time loop. Keep only one write in flight and
                        # perform it away from perception and control.
                        if self._image_future is not None and self._image_future.done():
                            try:
                                if not self._image_future.result():
                                    self.log("Observation image write failed")
                            except Exception as exc:
                                self.log("Observation image write failed: %s",exc)
                            self._image_future=None
                        if self._image_future is None:
                            image_dir=ROOT/"data"/"observation_images"; image_dir.mkdir(parents=True,exist_ok=True)
                            image_path=image_dir/f"obs_{time.time_ns()}.jpg"
                            self._image_future=self._image_executor.submit(
                                cv2.imwrite,str(image_path),frame,[int(cv2.IMWRITE_JPEG_QUALITY),82])
                            self._last_observation_image_at=mono; self._last_observation_image_state=scene.state
                    stage_t=time.perf_counter()
                    self.store.observation(self.attempt_id,capture_wall_ts,frame.shape,scene,(time.perf_counter()-loop_start)*1000,device_resolution,self.physics.state,image_path)
                    stage_totals["store"]+=(time.perf_counter()-stage_t)*1000
                    if scene.player:
                        motion=self.physics.observe(scene.player[1],ts,frame_height=h)
                        self.attempt_max_speed=max(self.attempt_max_speed,abs(motion.velocity))
                    if self.attempt_id:
                        if self._prev_shields is not None and scene.shields is not None:
                            if scene.shields<self._prev_shields:
                                used=self._prev_shields-scene.shields
                                self.shields_used+=used; self.collisions+=used
                                self.store.event(self.attempt_id,"shield_used",f"remaining={scene.shields}")
                            elif scene.shields>self._prev_shields:
                                self.green_orbs+=scene.shields-self._prev_shields
                                self.store.event(self.attempt_id,"green_orb_collected",f"shields={scene.shields}")
                        if scene.shields is not None:
                            self._prev_shields=scene.shields
                        if scene.blue_progress is not None:
                            if self._prev_blue_progress is not None and scene.blue_progress>self._prev_blue_progress+.12:
                                self.blue_orbs+=max(1,round((scene.blue_progress-self._prev_blue_progress)*5))
                                self.store.event(self.attempt_id,"blue_orb_progress",f"progress={scene.blue_progress:.2f}")
                            self._prev_blue_progress=scene.blue_progress
                        if bool(scene.power_active) and not bool(getattr(self,"_prev_power_active",False)):
                            self.store.event(self.attempt_id,"power_up_activated","vision state changed to active")
                        self._prev_power_active=bool(scene.power_active)
                        if scene.next_obstacle_x is not None and scene.player:
                            if self._prev_wall_x is not None:
                                if scene.next_obstacle_x-self._prev_wall_x>w*.25:
                                    if not getattr(self,"_current_pillar_counted",False):
                                        self.successful_passages+=1
                                        self.store.event(self.attempt_id,"obstacle_passed",f"count={self.successful_passages}")
                                    self._current_pillar_counted=False
                                elif not getattr(self,"_current_pillar_counted",False) and scene.next_obstacle_x<=scene.player[0]:
                                    self.successful_passages+=1
                                    self._current_pillar_counted=True
                                    self.store.event(self.attempt_id,"obstacle_passed",f"count={self.successful_passages}")
                            self._prev_wall_x=scene.next_obstacle_x
                    self.current_scene=scene
                    stage_t=time.perf_counter()
                    decision=self.controller.decide(scene,h,ts)
                    if self.learned_policy and self.runtime_mode=='ai' and scene.state==ScreenState.PLAYING and scene.player:
                        try:
                            policy_obs=scene_observation(scene,self.physics,w,h,self._last_policy_action if hasattr(self,'_last_policy_action') else 0)
                            learned_action=self.learned_policy.predict(policy_obs)
                            decision.tap=bool(learned_action)
                            decision.reason=f"{self.learned_policy.algorithm} {('TAP' if learned_action else 'WAIT')} ({self.learned_policy.last_latency_ms:.1f} ms)"
                            self._last_policy_action=learned_action
                        except Exception as exc:
                            self.learned_policy=None; self.learned_policy_name='Heuristic baseline (policy inference failed)'
                            self.log('Policy inference failed; falling back to heuristic: %s',exc)
                    if not self.automation_allowed:
                        decision.tap=False
                        decision.reason='observation only; Ranked automation is not authorized'
                    stage_totals["controller"]+=(time.perf_counter()-stage_t)*1000
                    self.current_decision=decision
                    if scene.state!=ScreenState.AD:
                        self._ad_since=None
                    action="tap" if decision.tap else "wait"
                    if decision.tap:
                        self._submit_touch(.50,.50)
                        self.attempt_taps+=1
                    if self.attempt_id and time.perf_counter()-self.last_store>.12:
                        self.store.frame(self.attempt_id,scene,self.physics.state,action,decision.risk,(time.perf_counter()-loop_start)*1000)
                        self.last_store=time.perf_counter()
                    if scene.state!=ScreenState.UNKNOWN:
                        self._unknown_since=None
                    if scene.state==ScreenState.MENU:
                        self._unknown_since=None
                        if self._restart_in_progress and time.monotonic()<self._restart_due:
                            self.status="Waiting for game menu"
                        else:
                            if time.monotonic()<self._next_attempt_at:
                                self.status="Waiting before next Ranked attempt"
                            else:
                                self._restart_in_progress=False
                                self._restart_due=0
                                self._tap_menu()
                    elif scene.state==ScreenState.COUNTDOWN:
                        self.status="Ranked countdown"
                        if self.attempt_id is None and scene.player is not None: self._open_attempt()
                    elif scene.state==ScreenState.PLAYING:
                        if self.attempt_id is None and scene.player is not None:
                            self._open_attempt()
                        elif (self.attempt_id is None and self.automation_allowed and self._menu_tapped
                              and scene.player is None and not self._restart_in_progress
                              and time.monotonic()-self._menu_tap_at>20.0):
                            # Play Ranked can answer with a full-screen ad that has
                            # no recognized close control, which looks like bare
                            # gameplay. Nothing has started, so force-stop and
                            # relaunch instead of waiting on it.
                            self.log("No gameplay 20s after selecting Ranked; force-stopping and relaunching the app")
                            self._restart()
                        self.status=f"Playing | {decision.reason}"
                        self._menu_tapped=True
                    elif scene.state==ScreenState.REVIVE:
                        if self.automation_allowed: self._handle_revive()
                    elif scene.state==ScreenState.POPUP:
                        self._restart_in_progress=False
                        if scene.popup_kind=="no_active_contest":
                            self.status="Ranked contest unavailable; waiting to retry"
                            if not self.automation_allowed:
                                self.status="Ranked notice detected; automatic recovery is disabled"
                                self.log("No Active Contest detected, but Ranked input is disabled; dismiss tap withheld")
                            else:
                                # OCR provides a high-confidence exact dialog identity.
                                # Use the detected button when available; on low-resolution
                                # scrcpy frames the color component can be missed, so tap
                                # the known centered OK-button region for this dialog.
                                target=scene.popup_button or (0.50,0.57)
                                gap=1.5 if self._popup_taps<4 else 8.0
                                if time.monotonic()-self._last_popup_tap>=gap:
                                    self._submit_touch(*target)
                                    self.store.event(self.attempt_id,"contest_notice_dismiss_tap",
                                                     f"target={target};detected_button={scene.popup_button is not None};count={self._popup_taps+1}")
                                    self._last_popup_tap=time.monotonic()
                                    self._popup_taps+=1
                                    self.log("Dismissed No Active Contest notice (tap %d; %s button)",
                                             self._popup_taps,"detected" if scene.popup_button else "known-position fallback")
                                    if self.attempt_id is None:
                                        delay=max(30.0,min(300.0,float(self.config.get("no_contest_retry_s",60))))
                                        self._next_attempt_at=time.monotonic()+delay
                                else:
                                    remaining=gap-(time.monotonic()-self._last_popup_tap)
                                    self.status=f"No Active Contest: retrying OK in {max(0.0,remaining):.0f}s"
                        else:
                            self.status="Game popup detected; pausing input for safety"
                            if scene.popup_text:
                                signature=scene.popup_text.strip().casefold()
                                if signature!=self._last_popup_signature:
                                    self._last_popup_signature=signature
                                    self.log("Unrecognized game popup; input paused: %s",scene.popup_text[:100].replace("\n"," "))
                            # OCR is asynchronous. If an unknown button-bearing
                            # interstitial remains after selecting Ranked and
                            # no attempt starts, force-stop/relaunch instead of
                            # leaving the runner paused indefinitely.
                            if (self.automation_allowed and self.attempt_id is None and self._menu_tapped
                                    and scene.popup_kind in ("checking", "unknown")
                                    and time.monotonic()-self._menu_tap_at>=12.0
                                    and time.monotonic()-self._last_ad_restart>6.0):
                                self._last_ad_restart=time.monotonic()
                                self.log("Unclassified popup persisted after Play Ranked; force-stopping and relaunching the app")
                                self._restart()
                        if self.attempt_id and time.monotonic()-self.attempt_started>30 and scene.popup_kind=="no_active_contest":
                            self._finish_attempt(scene,"ranked_contest_unavailable",status="interrupted")
                    elif scene.state==ScreenState.FAILED_PROMPT:
                        if self.automation_allowed: self._handle_failed_prompt()
                    elif scene.state==ScreenState.GAME_OVER:
                        had_attempt=self.attempt_id is not None
                        if had_attempt:
                            self._finish_attempt(scene)
                        if self.auto_restart and self.automation_allowed and not self.stop_event.is_set() and (had_attempt or not self._menu_tapped):
                            self._restart()
                    elif scene.state==ScreenState.AD:
                        # Ads can appear instead of the match after the Play
                        # Ranked tap. Nothing in an ad is ever tapped (its
                        # controls lead to install links), so use the same
                        # force-stop and relaunch recovery as a stalled game.
                        self._ad_since=None
                        if not self.automation_allowed:
                            self.status="Ad detected; automatic recovery is disabled"
                        elif self._restart_in_progress:
                            self.status="Restarting game after an ad"
                        elif time.monotonic()-self._last_ad_restart>6.0:
                            self._last_ad_restart=time.monotonic()
                            self.log("Ad detected instead of the Ranked match; force-stopping and relaunching the app")
                            self._restart()
                        else:
                            self.status="Ad detected; restarting game"
                    elif scene.state==ScreenState.UNKNOWN:
                        if self._unknown_since is None: self._unknown_since=time.monotonic()
                        if time.monotonic()-self._unknown_since>25:
                            self.log("Screen state unknown for 25s; trying app recovery")
                            self._restart(); self._unknown_since=None
                    if self._restart_in_progress and time.monotonic()>self._restart_timeout:
                        self.log("Game did not return to the menu after restart; retrying recovery")
                        self._restart_in_progress=False
                        self._restart()
                    self._last_state=scene.state
                    stage_t=time.perf_counter()
                    if self.frames % 2 == 0:
                        overlay=(self.vision.annotate(frame,scene,decision.predicted)
                                 if self.debug and getattr(self,"show_video_preview",True) else frame)
                        self._publish({"frame":overlay,"scene":scene,"decision_obj":decision})
                    else:
                        self._publish({"scene":scene,"decision_obj":decision})
                    stage_totals["publish"]+=(time.perf_counter()-stage_t)*1000
                    stage_samples+=1
                    count+=1
                    if time.perf_counter()-frame_window>=1:
                        self.frame_rate=count/(time.perf_counter()-frame_window)
                        count=0; frame_window=time.perf_counter()
                    self.processing_ms=(time.perf_counter()-loop_start)*1000
                    if time.perf_counter()-last_stats>5.0:
                        last_stats=time.perf_counter(); self.status=self.status[:110]
                        n=max(1,stage_samples); st={k:round(v/n,1) for k,v in stage_totals.items()}
                        self.log("Live cadence: %.1f FPS; frame %.1f ms; capture age %.1f ms; stages ms=%s",
                                 self.frame_rate,self.processing_ms,self.capture_age_ms,st)
                        stage_totals={k:0.0 for k in stage_totals};stage_samples=0
                    target_fps=max(30.0,min(60.0,float(self.config.get("target_fps",30))))
                    frame_remaining=(1.0/target_fps)-(time.perf_counter()-loop_start)
                    if frame_remaining>0:
                        time.sleep(frame_remaining)
                    consecutive_errors=0
                except Exception as exc:
                    consecutive_errors+=1
                    self.log("Frame loop error (%d): %s",consecutive_errors,exc)
                    if consecutive_errors>=5:
                        self.capture.close()
                        self.device.reconnect()
                        self._start_capture()
                        consecutive_errors=0
                    time.sleep(.1)
        except Exception as exc:
            self.status=f"Error: {exc}"
            self.log("Agent startup failed: %s",exc)
        finally:
            if self._input_future is not None:
                try: self._input_future.result(timeout=3)
                except Exception as exc: self.logger.warning("Pending ADB input did not finish cleanly: %s",exc)
            if self.capture:
                self.capture.close()
            self.device.close()
            if self.attempt_id:
                self.store.finish_attempt(self.attempt_id,None,time.perf_counter()-self.attempt_started,self.attempt_max_speed,0,"stopped",vars(self.controller.params),"interrupted")
                self.attempt_id=None
            self.store.db.commit()
            self.store.flush_observations()
            self.running=False
            if self.status not in ("Attempt limit reached",) and not self.status.startswith("Error:"):
                self.status="Stopped"
            self._publish({})

    def close(self):
        self.stop()
        if self.worker and self.worker.is_alive():
            self.worker.join(timeout=10)
        self._input_executor.shutdown(wait=True,cancel_futures=False)
        self._image_executor.shutdown(wait=True,cancel_futures=False)
        self.popup_monitor.close()
        self.store.close()
