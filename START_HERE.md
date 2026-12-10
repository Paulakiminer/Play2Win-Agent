# Start Play2Win on a fresh Windows computer

## 1. Install the two phone tools

Install Android Platform Tools (for `adb`) and [scrcpy](https://github.com/Genymobile/scrcpy), then add their `platform-tools` and scrcpy folders to Windows `PATH`. Install 64-bit Python 3.13 with the Python Launcher. Restart PowerShell after updating PATH.

## 2. Download and set up

Because this repository is private, the owner must first add your GitHub account under **Settings → Collaborators**. Then clone it and open the cloned `Play2Win-Agent` folder. Double-click **Start-Play2Win.bat**. On the first launch it creates `.venv`, installs the pinned Python dependencies, creates a local `config.json` from `config.example.json`, and makes the runtime folders. The initial Torch installation can take several minutes. Later launches reuse the environment.

```powershell
git clone https://github.com/Paulakiminer/Play2Win-Agent.git
cd Play2Win-Agent
```

You can also run the setup explicitly in PowerShell:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\setup.ps1
.\Start-Play2Win.bat
```

The generated `config.json`, attempt database, logs, screenshots and checkpoints stay local and are intentionally not uploaded to GitHub. Missing writable folders are recreated automatically at startup.

## 3. Connect the phone

Unlock the Redmi, connect USB, enable USB debugging, and accept the debugging prompt shown on the phone. Check that `adb devices -l` lists it with status `device`. Start-Play2Win opens the dashboard; press **Start** after the connection is authorized.

If the phone is unavailable, the dashboard and simulator tools still open, but real phone capture and control cannot run. AI gameplay also needs a real policy checkpoint; a fresh source checkout does not contain a fabricated model. Automation mode does not need a model.

## Commands

Run from the repository folder:

| Purpose | Command |
| --- | --- |
| Integrated dashboard | `Start-Play2Win.bat` |
| Automation mode | `.\.venv\Scripts\python.exe -m play2win.main --mode automation` |
| Learned AI mode (requires checkpoint) | `.\.venv\Scripts\python.exe -m play2win.main --mode ai` |
| Recurrent PPO simulator training | `.\.venv\Scripts\python.exe -m play2win.main --mode train --algorithm recurrent_ppo --timesteps 16384` |
| PPO / Recurrent PPO / DQN benchmark | `.\.venv\Scripts\python.exe -m play2win.main --mode train --benchmark --timesteps 16384` |
| Real-device online training | `.\.venv\Scripts\python.exe -m play2win.main --mode online-train --timesteps 2048` |
| Original Phase 1 live feed | `.\.venv\Scripts\python.exe -m play2win.phase1` |

## If startup fails

- Run `Set-ExecutionPolicy -Scope Process Bypass` only for the current PowerShell window if script policy blocks setup.
- Run ` .\.venv\Scripts\python.exe -m pip install -r requirements.txt` to repair missing Python packages.
- Run `adb devices -l`; `unauthorized` means accept the prompt on the unlocked phone. `offline` means reconnect USB and retry.
- If `adb` or `scrcpy` is not found, add their install folders to PATH and reopen the launcher.
- Check `logs\play2win.log` for app, capture, and recovery errors.
