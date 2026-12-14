"""Integrated Play2Win entry points: dashboard, automation, AI, training, export."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_config() -> dict:
    return json.loads((ROOT / "config.json").read_text(encoding="utf-8"))


def run_training(args) -> None:
    from .train_reinforcement_learning import main as train_main
    argv = sys.argv[:]
    sys.argv = ["play2win.train_reinforcement_learning", "--algorithm", args.algorithm, "--timesteps", str(args.timesteps),
                "--seed", str(args.seed), "--episodes", str(args.episodes)]
    if args.resume:
        sys.argv += ["--resume", args.resume]
    if args.benchmark:
        sys.argv += ["--benchmark"]
    if args.no_promote:
        sys.argv += ["--no-promote"]
    try:
        train_main()
    finally:
        sys.argv = argv


def run_dashboard(runtime_mode: str) -> None:
    from .dashboard import launch
    from .single_process_guard import InstanceGuard
    config = load_config()
    config["runtime_mode"] = runtime_mode
    guard = InstanceGuard(ROOT)
    if not guard.acquire_or_signal():
        print("Play2Win is already running; sent a resume and foreground request.")
        return
    try:
        launch(config, guard)
    finally:
        guard.close()


def main() -> None:
    parser = argparse.ArgumentParser(prog="play2win",
                                     description="Play2Win automation and reinforcement-learning agent.")
    parser.add_argument("--mode", default="dashboard",
                        choices=["dashboard", "automation", "ai", "train", "online-train", "export"],
                        help="dashboard: integrated UI; automation: heuristic control; ai: learned policy; "
                             "train: simulator training; online-train: real-device on-policy training; "
                             "export: dump observation dataset")
    parser.add_argument("--algorithm", choices=["recurrent_ppo", "ppo", "dqn"], default="recurrent_ppo")
    parser.add_argument("--environment", choices=["simulator"], default="simulator")
    parser.add_argument("--timesteps", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--episodes", type=int, default=20, help="Deterministic evaluation episodes")
    parser.add_argument("--resume", default=None)
    parser.add_argument("--benchmark", action="store_true", help="Compare PPO, Recurrent PPO and DQN")
    parser.add_argument("--no-promote", action="store_true")
    parser.add_argument("--out", default="data/exports/play2win_observations.jsonl")
    args = parser.parse_args()

    if args.mode == "train":
        run_training(args)
    elif args.mode == "online-train":
        from .online_device_training import run
        print(run(total_timesteps=args.timesteps, resume=args.resume, algorithm=args.algorithm))
    elif args.mode == "export":
        from .attempt_database import export_observation_dataset_readonly
        config = load_config()
        print(export_observation_dataset_readonly(ROOT / config.get("database", "data/play2win.sqlite3"), args.out))
    elif args.mode == "ai":
        run_dashboard("ai")
    elif args.mode == "automation":
        run_dashboard("automation")
    else:
        run_dashboard(load_config().get("runtime_mode", "automation"))


if __name__ == "__main__":
    main()
