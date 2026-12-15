"""Launch the Play2Win dashboard and autonomous runner."""

from __future__ import annotations

from .dashboard import launch
from .instance import InstanceGuard
from .main_config import ROOT, load_config


def main():
    config=load_config()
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
