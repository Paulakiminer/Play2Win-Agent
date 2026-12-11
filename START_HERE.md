# Start Play2Win on a fresh Windows computer

## 1. Install Python

Install 64-bit Python 3.13 with the Python Launcher. The setup script obtains the official Windows scrcpy package and, if ADB is not already on PATH, asks before downloading Google's Platform-Tools package. The app uses those local tool files automatically; no PATH edits are needed.

## 2. Download and set up

Because this repository is private, the owner must first add your GitHub account under **Settings → Collaborators**. Then clone it and open the cloned `Play2Win-Agent` folder. Double-click **Start-Play2Win.bat**. On the first launch it creates `.venv`, installs the pinned Python dependencies, provisions scrcpy/ADB as needed, creates a local `config.json` from `config.example.json`, and makes the runtime folders. The initial Torch installation can take several minutes. Later launches reuse the environment and local tool files. Dashboard automation captures scrcpy off-screen through Windows Graphics Capture, so the phone mirror does not cover the computer. The standalone Phase 1 viewer remains visible. After the first setup, double-click `Start Play2Win.vbs` to launch the dashboard without opening a command window.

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

## 3. Connect the Android game device

Unlock the Android tablet, connect it to the Windows computer by USB, enable USB debugging, and accept the debugging prompt on the tablet. Install Play2Win on the tablet first. Check that `adb devices -l` lists it with status `device`. The controller reads the tablet's model and display size from Android and scales touch coordinates to that display.

Start-Play2Win opens the dashboard. If only one Android device is authorized, leave **ADB serial** blank. If multiple devices are attached, copy the tablet's serial from `adb devices -l` into the dashboard's **Android game device** field and press **Apply before Start**. Then press **Start**.

The Python controller and dashboard run on Windows; the tablet is the game device. They do not run directly on Android. Tablet game layouts have not been tested on this project; the game must be installed and support its own tablet display layout. AI gameplay also needs a real policy checkpoint; a fresh source checkout does not contain a fabricated model. Automation mode does not need a model.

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
- Run `adb devices -l`; `unauthorized` means accept the prompt on the unlocked tablet. `offline` means reconnect USB and retry.
- If ADB setup asks for Google SDK terms, type `YES` only if you accept those terms. If you decline, install Platform-Tools yourself, add it to PATH, and rerun setup.
- Check `logs\play2win.log` for app, capture, and recovery errors.
