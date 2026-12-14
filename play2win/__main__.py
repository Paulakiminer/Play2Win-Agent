"""Launch the Play2Win dashboard and autonomous runner."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from .dashboard import launch
from .single_process_guard import InstanceGuard


ROOT=Path(__file__).resolve().parents[1]


def main():
    config=json.loads((ROOT/"config.json").read_text(encoding="utf-8"))
    instance=InstanceGuard(ROOT)
    if not instance.acquire_or_signal():
        print("Play2Win is already running; sent a resume and foreground request.")
        return
    try:
        launch(config,instance)
    finally:
        instance.close()


if __name__=="__main__":
    main()
