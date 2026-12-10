"""Shared first-run configuration and runtime-directory bootstrap."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNTIME_DIRS = (
    "data",
    "data/results",
    "data/observation_images",
    "data/score_ocr",
    "data/reports",
    "data/exports",
    "checkpoints/gameplay/active",
    "checkpoints/ocr",
    "logs",
)


def ensure_runtime_layout() -> None:
    """Create writable app folders on fresh GitHub checkouts."""
    for relative in RUNTIME_DIRS:
        (ROOT / relative).mkdir(parents=True, exist_ok=True)


def load_config() -> dict:
    """Load local config, creating it from the tracked example exactly once."""
    config_path = ROOT / "config.json"
    example_path = ROOT / "config.example.json"
    if not config_path.exists():
        if not example_path.is_file():
            raise FileNotFoundError(
                f"Missing {config_path.name} and {example_path.name}. "
                "Restore the tracked example configuration or reclone the repository."
            )
        try:
            with example_path.open("r", encoding="utf-8") as source:
                defaults = json.load(source)
            # Exclusive create avoids overwriting a config created by another
            # application instance at the same time.
            with config_path.open("x", encoding="utf-8") as target:
                json.dump(defaults, target, indent=2)
                target.write("\n")
        except FileExistsError:
            pass
        print("Created config.json from config.example.json; review local device paths if needed.")

    try:
        with config_path.open("r", encoding="utf-8") as stream:
            config = json.load(stream)
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Could not read {config_path}: {exc}") from exc
    if not isinstance(config, dict):
        raise RuntimeError(f"{config_path} must contain a JSON object.")
    ensure_runtime_layout()
    return config
