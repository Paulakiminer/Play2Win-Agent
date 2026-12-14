"""On-policy Recurrent PPO / PPO training and recurrent inference helpers.

This module intentionally accepts a real Gymnasium environment. It never turns
the historical heuristic log into fake on-policy PPO experience.
"""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np
import gymnasium as gym
from gymnasium import spaces

ROOT=Path(__file__).resolve().parents[1]
CHECKPOINTS=ROOT/'checkpoints'/'gameplay'
ACTIVE_DIR=CHECKPOINTS/'active'


def active_checkpoint():
    """The promoted checkpoint, if one has passed the promotion gate."""
    path=ACTIVE_DIR/'policy.zip'
    return str(path) if path.exists() else None


def ai_status():
    """Metrics of the promoted checkpoint (written by train_rl.promote)."""
    path=ACTIVE_DIR/'best.json'
    if not path.exists(): return {}
    try: return json.loads(path.read_text(encoding='utf-8'))
    except (ValueError,OSError): return {}

# Stable, normalized observation contract shared by PPO, RecurrentPPO and DQN.
OBSERVATION_KEYS=('player_y','velocity','acceleration','orientation','gap_center','gap_width','obstacle_distance','obstacle_speed','shields','blue_progress','power_active','previous_action','confidence')
OBSERVATION_LOW=np.array([0,-1,-1,-1,0,0,0,-1,0,0,0,0,0],dtype=np.float32)
OBSERVATION_HIGH=np.ones(13,dtype=np.float32)

def scene_observation(scene,physics,frame_width,frame_height,previous_action=0):
    """Convert a fresh vision scene to the shared policy feature contract."""
    h=max(1,frame_height); w=max(1,frame_width); player=scene.player
    y=float(player[1]/h) if player else .5
    # Screen fractions per second, matching the simulator's observation exactly.
    vel=float(np.clip(physics.state.velocity/h,-1,1)); acc=float(np.clip(physics.state.acceleration/h,-1,1))
    gap=scene.gap or (.4,.6); center=float(np.clip((gap[0]+gap[1])/2,0,1)); width=float(np.clip(gap[1]-gap[0],0,1))
    distance=float(np.clip(((scene.next_obstacle_x or w)-(player[0] if player else 0))/w,0,1))
    speed=float(np.clip((scene.obstacle_speed or 0)/w,-1,1))
    obs=np.asarray([y,vel,acc,float(np.clip((scene.orientation or 0)/90,-1,1)),center,width,distance,speed,float(np.clip((scene.shields or 0)/2,0,1)),float(np.clip(scene.blue_progress or 0,0,1)),float(bool(scene.power_active)),float(previous_action),float(np.clip(scene.confidence,0,1))],np.float32)
    if not np.isfinite(obs).all(): raise ValueError('invalid vision state for policy')
    return np.clip(obs,OBSERVATION_LOW,OBSERVATION_HIGH)

class Play2WinGymEnv(gym.Env):
    """Gym wrapper around a real-device bridge implemented by the runtime.

    bridge.reset() -> (observation, info)
    bridge.step(action) -> (observation, reward, terminated, truncated, info)
    bridge.close() -> None
    """
    metadata={'render_modes':[]}
    def __init__(self,bridge):
        super().__init__(); self.bridge=bridge
        self.observation_space=spaces.Box(OBSERVATION_LOW,OBSERVATION_HIGH,dtype=np.float32)
        self.action_space=spaces.Discrete(2); self.episode_reward=0.; self.episode_steps=0
    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed); self.episode_reward=0.; self.episode_steps=0
        obs,info=self.bridge.reset(options or {})
        return self._valid(obs),info
    def step(self,action):
        action=int(action)
        if action not in (0,1): raise ValueError('action must be WAIT(0) or TAP(1)')
        obs,reward,terminated,truncated,info=self.bridge.step(action)
        self.episode_steps+=1; self.episode_reward+=float(reward)
        info=dict(info or {}); info['episode_steps']=self.episode_steps
        if terminated or truncated: info['episode']={'r':self.episode_reward,'l':self.episode_steps}
        return self._valid(obs),float(reward),bool(terminated),bool(truncated),info
    @staticmethod
    def _valid(obs):
        x=np.asarray(obs,dtype=np.float32).reshape(13)
        if not np.all(np.isfinite(x)): raise ValueError('environment produced stale/non-finite observation')
        return np.clip(x,OBSERVATION_LOW,OBSERVATION_HIGH)
    def close(self): self.bridge.close()

class PolicyWrapper:
    """Low-latency deterministic inference for PPO / RecurrentPPO checkpoints.

    The promotion slot holds whichever algorithm won the evaluation, so the
    loader must not assume a recurrent model (loading a PPO checkpoint through
    RecurrentPPO.load fails on the missing lstm_actor).
    """
    def __init__(self,model,version='candidate',recurrent=False):
        self.model=model; self.version=version; self.recurrent=recurrent
        self.algorithm='RecurrentPPO' if recurrent else 'PPO'
        self.state=None; self.episode_start=np.ones((1,),dtype=bool); self.last_latency_ms=0.
    @classmethod
    def load(cls,path,device='auto'):
        from sb3_contrib import RecurrentPPO
        path=Path(path)
        try:
            model=RecurrentPPO.load(str(path),device=device)
            return cls(model,path.stem,True)
        except Exception:
            from stable_baselines3 import PPO
            model=PPO.load(str(path),device=device)
            return cls(model,path.stem,False)
    def reset(self): self.state=None; self.episode_start=np.ones((1,),dtype=bool)
    def predict(self,observation):
        x=np.asarray(observation,dtype=np.float32).reshape(1,-1)
        if x.shape[1]!=13 or not np.isfinite(x).all(): self.reset(); return 0
        t=time.perf_counter()
        if self.recurrent:
            action,self.state=self.model.predict(x,state=self.state,episode_start=self.episode_start,deterministic=True)
            self.episode_start[:]=False
        else:
            action,_=self.model.predict(x,deterministic=True)
        self.last_latency_ms=(time.perf_counter()-t)*1000
        a=int(np.asarray(action).reshape(-1)[0])
        return a if a in (0,1) else 0


# Backwards-compatible name used by earlier callers.
RecurrentPolicy=PolicyWrapper

def build_model(algorithm,env,config=None,seed=17,device='auto'):
    """Create a fresh PPO-family model; all settings remain explicit/configurable."""
    from stable_baselines3 import PPO
    from stable_baselines3 import DQN
    from sb3_contrib import RecurrentPPO
    c=config or {}; common=dict(policy='MlpPolicy',env=env,learning_rate=float(c.get('learning_rate',3e-4)),gamma=float(c.get('gamma',.99)),seed=seed,device=device,verbose=1)
    if algorithm=='recurrent_ppo':
        common['policy']='MlpLstmPolicy'
        return RecurrentPPO(**common,n_steps=int(c.get('rollout_steps',256)),batch_size=int(c.get('batch_size',64)),n_epochs=int(c.get('epochs',5)),gae_lambda=float(c.get('gae_lambda',.95)),policy_kwargs={'lstm_hidden_size':128,'n_lstm_layers':1})
    if algorithm=='ppo': return PPO(**common,n_steps=int(c.get('rollout_steps',256)),batch_size=int(c.get('batch_size',64)),n_epochs=int(c.get('epochs',5)),gae_lambda=float(c.get('gae_lambda',.95)))
    if algorithm=='dqn': return DQN(**common,buffer_size=int(c.get('replay_size',50000)),learning_starts=int(c.get('learning_starts',1000)),batch_size=int(c.get('batch_size',64)),train_freq=4,gradient_steps=1,exploration_fraction=.2,target_update_interval=500)
    raise ValueError(f'unknown algorithm: {algorithm}')

def train(algorithm,env,total_timesteps,config=None,resume=None,run_name=None):
    """Train in the calibrated simulator via the single shared training path."""
    from .train_reinforcement_learning import run_training
    result,_=run_training(algorithm,total_timesteps,resume=resume)
    return result
