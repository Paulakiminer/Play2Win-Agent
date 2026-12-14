"""Train, evaluate, benchmark and promote gameplay policies in the local simulator.

The simulator is calibrated from recorded phone gameplay. These numbers are not
phone evidence: every promoted checkpoint still has to prove itself on the real
device before it is treated as anything more than a candidate.

Promotion is deliberately conservative. A candidate is copied to
``checkpoints/gameplay/active/policy.zip`` only when it beats the recorded best
by a clear margin on the shared evaluation protocol; a one-gate improvement is
noise, not progress.
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.vec_env import DummyVecEnv

from .recording_data_quality import DB
from .reinforcement_learning import CHECKPOINTS, build_model
from .game_simulator import CalibratedRunnerEnv, calibrate, one_step_validation

ACTIVE_DIR = CHECKPOINTS / "active"
EVAL_EPISODES = 20
EVAL_SEED_BASE = 900
# A candidate replaces the active checkpoint only when the gain is clear: either
# +2 gates in absolute terms, or at least a 50% relative improvement with a gain
# of one full gate. A single-gate difference on 20-30 episodes is noise.
PROMOTION_MARGIN_PASSAGES = 2.0
PROMOTION_RELATIVE_GAIN = 1.5
PROMOTION_MIN_RELATIVE_DELTA = 1.0

TRAIN_CONFIG = {
    "rollout_steps": 256,
    "batch_size": 64,
    "epochs": 5,
    "learning_rate": 3e-4,
    "gamma": .99,
    "gae_lambda": .95,
    "checkpoint_interval": 2048,
    "replay_size": 50000,
    "learning_starts": 512,
}


def evaluate(model, env, episodes=EVAL_EPISODES, recurrent=False):
    """Deterministic evaluation over fixed seeds, with dispersion reported."""
    out = []
    for episode in range(episodes):
        obs, _ = env.reset(seed=EVAL_SEED_BASE + episode)
        state = None
        start = np.ones((1,), dtype=bool)
        reward_sum = 0.0
        steps = 0
        passages = 0
        terminated = truncated = False
        while steps < env.max_steps:
            if recurrent:
                action, state = model.predict(obs, state=state, episode_start=start, deterministic=True)
            else:
                action = model.predict(obs, deterministic=True)[0]
            start[:] = False
            obs, reward, terminated, truncated, info = env.step(int(np.asarray(action).reshape(-1)[0]))
            reward_sum += reward
            steps += 1
            passages += int(info.get("event") == "obstacle_passage")
            if terminated or truncated:
                break
        out.append({"episode": episode + 1, "seed": EVAL_SEED_BASE + episode, "reward": reward_sum,
                    "steps": steps, "passages": passages, "terminated": bool(terminated)})
    passages = np.asarray([x["passages"] for x in out], dtype=float)
    rewards = np.asarray([x["reward"] for x in out], dtype=float)
    steps = np.asarray([x["steps"] for x in out], dtype=float)
    return {
        "episodes": episodes,
        "eval_seeds": [EVAL_SEED_BASE, EVAL_SEED_BASE + episodes - 1],
        "mean_passages": float(passages.mean()),
        "std_passages": float(passages.std(ddof=1)) if episodes > 1 else 0.0,
        "min_passages": int(passages.min()),
        "max_passages": int(passages.max()),
        "mean_reward": float(rewards.mean()),
        "std_reward": float(rewards.std(ddof=1)) if episodes > 1 else 0.0,
        "mean_steps": float(steps.mean()),
        "std_steps": float(steps.std(ddof=1)) if episodes > 1 else 0.0,
        "results": out,
    }


def load_model(algorithm, path, env=None):
    if algorithm == "recurrent_ppo":
        from sb3_contrib import RecurrentPPO
        return RecurrentPPO.load(path, env=env, device="cpu")
    from stable_baselines3 import DQN, PPO
    return (PPO if algorithm == "ppo" else DQN).load(path, env=env, device="cpu")


def promote(checkpoint: Path, result: dict) -> dict:
    """Copy a candidate to the active slot only if it clearly beats the best."""
    ACTIVE_DIR.mkdir(parents=True, exist_ok=True)
    best_file = ACTIVE_DIR / "best.json"
    current = None
    if best_file.exists():
        try:
            current = json.loads(best_file.read_text(encoding="utf-8"))
        except ValueError:
            current = None
    evaluation = result["evaluation"]
    metrics = {
        "algorithm": result["algorithm"],
        "checkpoint": str(ACTIVE_DIR / "policy.zip"),
        "candidate": str(checkpoint),
        "mean_passages": evaluation["mean_passages"],
        "std_passages": evaluation["std_passages"],
        "min_passages": evaluation["min_passages"],
        "max_passages": evaluation["max_passages"],
        "mean_reward": evaluation["mean_reward"],
        "std_reward": evaluation["std_reward"],
        "mean_steps": evaluation["mean_steps"],
        "eval_episodes": evaluation["episodes"],
        "timesteps": result["timesteps"],
        "gradient_updates": result["gradient_updates"],
        "environment": result["environment"],
        "promoted_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    if current is None:
        better = metrics["mean_passages"] > 0
        reason = ("first evaluated checkpoint with non-zero passages"
                  if better else "no baseline and the candidate scored 0 passages")
    else:
        best = float(current.get("mean_passages", 0.0))
        delta = metrics["mean_passages"] - best
        absolute = delta >= PROMOTION_MARGIN_PASSAGES
        relative = (metrics["mean_passages"] >= best * PROMOTION_RELATIVE_GAIN
                    and delta >= PROMOTION_MIN_RELATIVE_DELTA)
        better = absolute or relative
        reason = (f"mean passages {best:.2f} -> {metrics['mean_passages']:.2f} (delta {delta:+.2f}); "
                  f"promotion requires delta >= {PROMOTION_MARGIN_PASSAGES:.1f} or "
                  f">= {PROMOTION_RELATIVE_GAIN:.0f}x with delta >= {PROMOTION_MIN_RELATIVE_DELTA:.1f}")
    if better:
        shutil.copyfile(checkpoint, ACTIVE_DIR / "policy.zip")
        best_file.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        metrics["promoted"] = True
        metrics["reason"] = reason
        metrics["previous"] = current
        return metrics
    return {"promoted": False, "reason": reason, "current": current, "candidate": metrics}


def run_training(algorithm: str, timesteps: int, seed: int = 17, resume: str | None = None,
                 promote_best: bool = True, episodes: int = EVAL_EPISODES) -> tuple[dict, Path]:
    calibration = calibrate(DB)
    validation = one_step_validation(DB, calibration)
    check_env(CalibratedRunnerEnv(calibration, seed=seed), warn=True)
    env = DummyVecEnv([lambda: CalibratedRunnerEnv(calibration, seed=seed)])
    eval_env = DummyVecEnv([lambda: CalibratedRunnerEnv(calibration, seed=seed + 1000)])
    if resume:
        model = load_model(algorithm, resume, env)
    else:
        model = build_model(algorithm, env, TRAIN_CONFIG, seed, "cpu")
    run = CHECKPOINTS / f"{algorithm}_sim_{time.strftime('%Y%m%d_%H%M%S')}"
    run.mkdir(parents=True, exist_ok=True)
    callbacks = [
        CheckpointCallback(save_freq=int(TRAIN_CONFIG["checkpoint_interval"]), save_path=str(run),
                           name_prefix="rollout"),
        EvalCallback(eval_env, best_model_save_path=str(run / "best"), log_path=str(run / "eval"),
                     eval_freq=max(2048, timesteps // 5), n_eval_episodes=5, deterministic=True, verbose=0),
    ]
    start = time.perf_counter()
    model.learn(total_timesteps=int(timesteps), callback=callbacks,
                reset_num_timesteps=resume is None, progress_bar=False)
    elapsed = time.perf_counter() - start
    model.save(str(run / "final_model"))
    reloaded = load_model(algorithm, run / "final_model", None)
    metrics = evaluate(reloaded, CalibratedRunnerEnv(calibration, seed=seed + 2000),
                       episodes, algorithm == "recurrent_ppo")
    result = {
        "algorithm": algorithm,
        "environment": "calibrated local simulator",
        "seed": seed,
        "timesteps": int(model.num_timesteps),
        "elapsed_s": elapsed,
        "gradient_updates": int(getattr(model, "_n_updates", 0)),
        "resumed_from": resume,
        "calibration": calibration,
        "simulation_to_real_validation": validation,
        "evaluation": metrics,
        "checkpoint": str(run / "final_model.zip"),
        "reload_verified": True,
    }
    (run / "evaluation.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    if promote_best:
        result["promotion"] = promote(run / "final_model.zip", result)
    return result, run


def benchmark(timesteps: int, seed: int = 17, episodes: int = EVAL_EPISODES) -> dict:
    """Run every algorithm for exactly the same step budget and protocol."""
    rows = {}
    promotions = {}
    for algorithm in ("ppo", "dqn", "recurrent_ppo"):
        result, run = run_training(algorithm, timesteps, seed=seed, promote_best=True, episodes=episodes)
        evaluation = result["evaluation"]
        rows[algorithm] = {
            "mean_passages": evaluation["mean_passages"],
            "std_passages": evaluation["std_passages"],
            "min_passages": evaluation["min_passages"],
            "max_passages": evaluation["max_passages"],
            "mean_reward": evaluation["mean_reward"],
            "std_reward": evaluation["std_reward"],
            "mean_steps": evaluation["mean_steps"],
            "std_steps": evaluation["std_steps"],
            "gradient_updates": result["gradient_updates"],
            "elapsed_s": result["elapsed_s"],
            "checkpoint": str(run / "final_model.zip"),
        }
        promotions[algorithm] = result.get("promotion", {})
        print(f"[benchmark] {algorithm}: passages {evaluation['mean_passages']:.2f} "
              f"+- {evaluation['std_passages']:.2f}, steps {evaluation['mean_steps']:.1f}, "
              f"updates {result['gradient_updates']}, {result['elapsed_s']:.0f}s, "
              f"promoted={promotions[algorithm].get('promoted', False)}", flush=True)
    best = max(rows, key=lambda k: (rows[k]["mean_passages"], rows[k]["mean_reward"]))
    report = {
        "timesteps_per_algorithm": timesteps,
        "seed": seed,
        "eval_episodes": episodes,
        "environment": "calibrated local simulator",
        "results": rows,
        "best_algorithm": best,
        "promotions": promotions,
        "note": "Equal-budget simulator benchmark; it does not measure phone performance.",
    }
    out = CHECKPOINTS / f"benchmark_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    report["report"] = str(out)
    return report


def main():
    parser = argparse.ArgumentParser(description="Train Play2Win gameplay policies.")
    parser.add_argument("--algorithm", choices=["recurrent_ppo", "ppo", "dqn"], default="recurrent_ppo")
    parser.add_argument("--timesteps", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--episodes", type=int, default=EVAL_EPISODES)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--benchmark", action="store_true", help="Train and compare all three algorithms")
    parser.add_argument("--no-promote", action="store_true")
    args = parser.parse_args()
    if args.benchmark:
        print(json.dumps(benchmark(args.timesteps, args.seed, args.episodes), indent=2))
        return
    result, _ = run_training(args.algorithm, args.timesteps, args.seed, args.resume,
                             promote_best=not args.no_promote, episodes=args.episodes)
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
