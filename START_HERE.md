# Start Play2Win on a fresh Windows computer

## 1. Install Python

Install 64-bit Python 3.13 with the Python Launcher. The setup script obtains the official Windows scrcpy package and, if ADB is not already on PATH, asks before downloading Google's Platform-Tools package. The app uses those local tool files automatically; no PATH edits are needed.

## 2. Download and set up

Because this repository is private, the owner must first add your GitHub account under **Settings → Collaborators**. Then clone it and open the cloned `Play2Win-Agent` folder. Double-click **Start-Play2Win.bat**. On the first launch it creates `.venv`, installs the pinned Python dependencies, provisions scrcpy/ADB as needed, creates a local `config.json` from `config.example.json`, and makes the runtime folders. The initial Torch installation can take several minutes. Later launches reuse the environment and local tool files.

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

The generated `config.json`, downloaded tools, attempt database, logs, screenshots and checkpoints stay local and are intentionally not uploaded to GitHub. Missing writable folders are recreated automatically at startup.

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
- If ADB setup asks for Google SDK terms, type `YES` only if you accept those terms. If you decline, install Platform-Tools yourself, add it to PATH, and rerun setup.
- Check `logs\play2win.log` for app, capture, and recovery errors.
