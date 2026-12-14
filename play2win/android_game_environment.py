"""Real Android Gym bridge. Fails closed unless Ranked automation is permitted."""
from __future__ import annotations
import json,re,sqlite3,time
from pathlib import Path
import numpy as np
from .android_device import AndroidDevice
from .screen_capture import ScrcpyCapture
from .game_screen_vision import Vision,ScreenState
from .player_physics import PhysicsModel
from .score_reader import ScoreReader
from .popup_handler import PopupMonitor
from .reinforcement_learning import OBSERVATION_KEYS

ROOT=Path(__file__).resolve().parents[1]
class AndroidGameBridge:
    def __init__(self,config,log=print):
        self.config=config; self.log=log; self.android_device=AndroidDevice(config,log); self.screen_capture=None; self.game_screen_vision=Vision(); self.player_physics=PhysicsModel(); self.score_reader=ScoreReader(); self.popup=PopupMonitor(ScoreReader()); self.prev=None; self.prev_action=0; self.prev_shields=None; self.prev_blue=None; self.attempt_id=None; self.steps=0; self.reward_total=0.; self.serial=None
        self.db=sqlite3.connect(ROOT/config.get('database','data/play2win.sqlite3'),check_same_thread=False)
        self.db.execute('''CREATE TABLE IF NOT EXISTS rl_transitions_live(id INTEGER PRIMARY KEY,attempt_id INTEGER,ts_obs REAL,ts_action REAL,ts_next REAL,observation TEXT,action INTEGER,next_observation TEXT,reward REAL,reward_components TEXT,terminated INTEGER,truncated INTEGER,algorithm TEXT,model_version TEXT,mode_verified INTEGER)'''); self.db.commit()
    def _frame_scene(self):
        frame,ts=self.screen_capture.read(); scene=self.game_screen_vision.observe(frame)
        if scene.player: self.motion=self.player_physics.observe(scene.player[1],ts)
        else: self.motion=self.player_physics.state
        return frame,scene,ts
    def _obs(self,scene,w,h):
        py=scene.player[1]/h if scene.player else .5; vel=float(np.clip(self.motion.velocity/max(1,h),-1,1)); acc=float(np.clip(self.motion.acceleration/max(1,h),-1,1))
        gap=scene.gap or (.4,.6); center=float(np.clip((gap[0]+gap[1])/2,0,1)); width=float(np.clip(gap[1]-gap[0],0,1))
        dx=float(np.clip(((scene.next_obstacle_x or w)-scene.player[0])/w,0,1)) if scene.player else 1.
        speed=float(np.clip((scene.obstacle_speed or 0)/w,-1,1)); shields=float(np.clip((scene.shields or 0)/2,0,1)); blue=float(np.clip(scene.blue_progress or 0,0,1)); power=float(bool(scene.power_active)); conf=float(np.clip(scene.confidence,0,1))
        obs=np.asarray([py,vel,acc,float(np.clip((scene.orientation or 0)/90,-1,1)),center,width,dx,speed,shields,blue,power,float(self.prev_action),conf],np.float32)
        if not np.isfinite(obs).all(): raise RuntimeError('invalid/stale game observation')
        return obs
    def reset(self,options=None):
        if not self.config.get('ranked_automation_permitted',False): raise PermissionError('Ranked automation is disabled until game rules explicitly permit bots; no Practice fallback is allowed.')
        if self.screen_capture: self.screen_capture.close(); self.screen_capture=None
        # Always relaunch: a previous run can leave the app on a score card, a
        # revive offer or mid-match, none of which can reach the mode menu.
        self.android_device.connect(); self.android_device.ensure_game_foreground(force_restart=True,timeout=30); self.screen_capture=ScrcpyCapture(self.config,self.android_device,self.log); self.screen_capture.start(); self.game_screen_vision=Vision(); self.player_physics=PhysicsModel()
        deadline=time.monotonic()+45; verified=False; loop_start=time.monotonic(); restarts=0
        while time.monotonic()<deadline:
            frame,scene,_=self._frame_scene()
            if (scene.state in (ScreenState.GAME_OVER,ScreenState.REVIVE,ScreenState.PLAYING,ScreenState.POPUP)
                    and time.monotonic()-loop_start>6 and restarts<2):
                self.android_device.ensure_game_foreground(force_restart=True,timeout=30)
                restarts+=1; loop_start=time.monotonic(); continue
            if scene.state==ScreenState.MENU:
                # The mode screen shows both PLAY RANKED and PRACTICE buttons, so
                # the word "practice" alone is not evidence that it is selected.
                # Ranked is chosen by the calibrated button coordinate below.
                text=self.score_reader.read_text(frame).casefold()
                self.last_menu_text=text
                ranked_visible=bool(re.search(r'\branked\b',text))
                practice_selected=bool(re.search(r'practice\s*(mode)?\s*(is\s*)?(selected|active)',text))
                if ranked_visible and not practice_selected: verified=True; break
                time.sleep(.15); continue
            time.sleep(.1)
        if not verified:
            self.close(); raise RuntimeError('Could not positively verify Ranked mode on the visible menu; no gameplay input sent.')
        self.attempt_id=int(time.time()*1000); self.steps=0; self.reward_total=0.; self.prev_action=0; self.prev_shields=None; self.prev_blue=None; self.prev_power=False; self.lost_frames=0
        self.db.execute('insert into attempts(id,started_at,mode,status,controller_json) values(?,?,?,?,?)',(self.attempt_id,time.time(),'ranked','running',json.dumps({'policy':'recurrent_ppo'}))); self.db.commit()
        self.android_device.touch(.5,float(self.config.get('ranked_button_y',.756)))
        # Ranked often answers the first tap with a "No Active Contest" notice
        # that itself must be dismissed before the match starts; without this a
        # training episode died on the notice and relaunched the app.
        deadline=time.monotonic()+40; last_tap=time.monotonic(); retaps=0; last_log=time.monotonic()
        while time.monotonic()<deadline:
            frame,scene,_=self._frame_scene()
            if time.monotonic()-last_log>3:
                last_log=time.monotonic(); self.log(f'reset: waiting in {scene.state.value} (taps={retaps})')
            popup=self.popup.observe(frame,scene)
            if retaps<4 and time.monotonic()-last_tap>1.5:
                if popup and popup.button:
                    self.android_device.touch(*popup.button); retaps+=1; last_tap=time.monotonic()
                    self.log(f'reset: dismissed {popup.kind or "dialog"} at {popup.button}')
                elif scene.state==ScreenState.MENU:
                    self.android_device.touch(.5,float(self.config.get('ranked_button_y',.756)))
                    retaps+=1; last_tap=time.monotonic()
            if scene.state in (ScreenState.PLAYING,ScreenState.COUNTDOWN) and scene.player:
                h,w=frame.shape[:2]; self.prev=self._obs(scene,w,h); self.prev_scene=scene; self.prev_ts=time.perf_counter(); self.episode_start=time.perf_counter(); return self.prev,{'mode':'ranked','mode_verified':True,'attempt_id':self.attempt_id}
            time.sleep(.05)
        self.close(); raise TimeoutError('Ranked selection did not enter gameplay')
    def step(self,action):
        if self.screen_capture is None or self.prev is None: raise RuntimeError('call reset() before step()')
        action=int(action)
        if action not in (0,1): raise ValueError('action must be WAIT=0 or TAP=1')
        ts_obs=time.perf_counter(); ts_action=time.perf_counter()
        if action==1: self.android_device.touch(.5,.5)
        ts_action_done=time.perf_counter(); time.sleep(float(self.config.get('rl_action_interval_s',.14)))
        frame,scene,ts_capture=self._frame_scene(); h,w=frame.shape[:2]
        if not scene.player and scene.state==ScreenState.PLAYING: raise RuntimeError('player detection lost; refusing to train on invalid observation')
        # Vision drops the craft on a minority of live frames. Treating one such
        # frame as "not gameplay" used to truncate a live run and force a full
        # relaunch (~25 s). Hold the last observation instead and only give up
        # after ~2 s without gameplay evidence.
        if scene.state in (ScreenState.PLAYING,ScreenState.COUNTDOWN,ScreenState.GAME_OVER): self.lost_frames=0
        else: self.lost_frames=getattr(self,'lost_frames',0)+1
        obs=self._obs(scene,w,h) if scene.player else self.prev
        reward=.005; parts={'survival':.005}; terminated=scene.state==ScreenState.GAME_OVER
        # Do not train on ads, menus, unclassified screens or popups as if they
        # were gameplay. End the fragment and let reset force-stop/relaunch.
        truncated=(scene.state not in (ScreenState.PLAYING,ScreenState.COUNTDOWN,ScreenState.GAME_OVER)) and self.lost_frames>=12
        if self.prev_shields is not None and scene.shields is not None and scene.shields<self.prev_shields: n=self.prev_shields-scene.shields; reward-=.35*n; parts['shield_loss']=-.35*n
        if self.prev_blue is not None and scene.blue_progress is not None and scene.blue_progress>self.prev_blue+.12: reward+=.15; parts['blue_progress']=.15
        if scene.shields is not None and self.prev_shields is not None and scene.shields>self.prev_shields: reward+=.25; parts['green_orb']=.25
        if bool(scene.power_active) and not self.prev_power: reward+=.35; parts['power_up_activated']=.35
        if self.prev_scene and self.prev_scene.player and scene.player and scene.next_obstacle_x is not None and self.prev_scene.next_obstacle_x is not None and self.prev_scene.next_obstacle_x>self.prev_scene.player[0] and scene.next_obstacle_x<=scene.player[0]: reward+=1.; parts['obstacle_passage']=1.
        if terminated: reward-=1.; parts['death']=-1.
        self.steps+=1
        max_steps=int(self.config.get('rl_episode_max_steps',3600)); truncated=truncated or (self.steps>=max_steps and not terminated)
        self.reward_total+=reward
        self.db.execute('insert into rl_transitions_live(attempt_id,ts_obs,ts_action,ts_next,observation,action,next_observation,reward,reward_components,terminated,truncated,algorithm,model_version,mode_verified) values(?,?,?,?,?,?,?,?,?,?,?,?,?,?)',(self.attempt_id,ts_obs,ts_action_done,ts_capture,json.dumps(self.prev.tolist()),action,json.dumps(obs.tolist()),reward,json.dumps(parts),int(terminated),int(truncated),'recurrent_ppo',self.config.get('active_model_version','untrained'),1)); self.db.commit()
        if terminated or truncated:
            self.db.execute("update attempts set ended_at=?,duration_s=?,status='complete',cause=?,collisions=?,successful_passages=?,controller_json=? where id=?",(time.time(),time.perf_counter()-self.episode_start,'game_over' if terminated else 'time_limit',int(parts.get('shield_loss',0)<0),int(parts.get('obstacle_passage',0)>0),json.dumps({'policy':'recurrent_ppo'}),self.attempt_id)); self.db.commit()
        self.prev=obs; self.prev_action=action; self.prev_shields=scene.shields; self.prev_blue=scene.blue_progress; self.prev_power=bool(scene.power_active); self.prev_scene=scene
        return obs,reward,terminated,truncated,{'attempt_id':self.attempt_id,'reward_components':parts,'ts_obs':ts_obs,'ts_action_done':ts_action_done,'ts_next':ts_capture,'mode_verified':True,'episode_reward':self.reward_total,'score':scene.score}
    def close(self):
        # VecEnv closes the wrapped env and the trainer closes the vector env,
        # so close() runs twice; the second call used to raise on the closed DB.
        if getattr(self,'_closed',False): return
        self._closed=True
        if self.screen_capture: self.screen_capture.close(); self.screen_capture=None
        try: self.popup.close()
        except Exception: pass
        try: self.db.commit(); self.db.close()
        except sqlite3.ProgrammingError: pass
