"""On-policy training from verified real-device transitions.

The promoted checkpoint in the simulator is a PPO model, so real-device
training resumes that same network instead of starting a fresh one: the point
is to adapt the learned policy to real perception, not to relearn from noise.
"""
from __future__ import annotations
import json,time
from pathlib import Path
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.vec_env import DummyVecEnv,VecMonitor
from .device_env import AndroidGameBridge
from .rl import Play2WinGymEnv,CHECKPOINTS
from .main_config import load_config

def _build(algorithm,env,cfg):
    common=dict(learning_rate=float(cfg.get('rl_learning_rate',3e-4)),gamma=.99,gae_lambda=.95,
                n_steps=int(cfg.get('rl_rollout_steps',128)),batch_size=int(cfg.get('rl_batch_size',64)),
                n_epochs=int(cfg.get('rl_epochs',5)),device='cpu',verbose=1)
    if algorithm=='ppo':
        from stable_baselines3 import PPO
        return PPO('MlpPolicy',env,**common)
    from sb3_contrib import RecurrentPPO
    return RecurrentPPO('MlpLstmPolicy',env,policy_kwargs={'lstm_hidden_size':128,'n_lstm_layers':1},**common)

def run(config=None,total_timesteps=8192,resume=None,algorithm='recurrent_ppo'):
    cfg=config or load_config()
    if not cfg.get('ranked_automation_permitted',False):
        raise PermissionError('Online phone training is disabled: explicit game-rule permission for automated Ranked play has not been configured.')
    bridge=AndroidGameBridge(cfg)
    env=VecMonitor(DummyVecEnv([lambda:Play2WinGymEnv(bridge)]))
    if resume:
        if algorithm=='ppo':
            from stable_baselines3 import PPO
            model=PPO.load(resume,env=env,device='cpu')
        else:
            from sb3_contrib import RecurrentPPO
            model=RecurrentPPO.load(resume,env=env,device='cpu')
    else:
        model=_build(algorithm,env,cfg)
    version=time.strftime(f'{algorithm}_device_%Y%m%d_%H%M%S'); out=CHECKPOINTS/version; out.mkdir(parents=True,exist_ok=True)
    callback=CheckpointCallback(save_freq=max(128,int(cfg.get('rl_checkpoint_steps',1024))),save_path=str(out),name_prefix='rollout')
    start=time.perf_counter(); start_steps=int(model.num_timesteps)
    try:
        model.learn(total_timesteps=int(total_timesteps),callback=callback,reset_num_timesteps=resume is None,progress_bar=False)
        model.save(str(out/'candidate_model'))
        metadata={'environment':'Android real game','device_serial':cfg.get('device_serial') or 'auto-selected',
                  'device_model':bridge.device.info.model if bridge.device.info else 'not reported',
                  'mode':'ranked','algorithm':algorithm,
                  'version':version,'base_checkpoint':resume,'timesteps_trained':int(model.num_timesteps)-start_steps,
                  'total_timesteps':int(model.num_timesteps),'gradient_updates':int(model._n_updates),
                  'elapsed_s':time.perf_counter()-start,'candidate':str(out/'candidate_model'),
                  'promotion':'not approved; real-game comparison required'}
        (out/'training.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
        return metadata
    finally:
        env.close()
