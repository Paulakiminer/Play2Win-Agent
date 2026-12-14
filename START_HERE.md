# Start Play2Win

## First launch on Windows

1. Clone or download this public repository. Install **Python 3.13** with the Python Launcher (`py`) enabled.
2. Connect and unlock the Android phone, enable USB debugging, and accept its authorization prompt.
3. From PowerShell in the project folder, run the launcher:

   ```powershell
   .\Start-Play2Win.bat
   ```

   On first launch it runs `setup.ps1`: creates `.venv`, installs `requirements.txt`, downloads the pinned scrcpy Windows build into `tools\scrcpy`, and uses ADB from `PATH` or offers to download Android Platform-Tools from Google. If it asks, type `YES` only if you accept Google's Android SDK terms. Setup creates the ignored local `config.json` from `config.example.json`.
4. The dashboard opens. The example config does not send Ranked input by default (`ranked_automation_permitted=false`, `auto_start=false`). Click **START**, then check the single authorization box only if you have confirmed the game rules allow automated Ranked play. That checkbox saves both required authorization settings; unchecking it disables Ranked input.

The app captures the scrcpy window off-screen through Windows Graphics Capture; it does not scan the desktop, and you do not need to keep a mirror overlay visible. The dashboard preview is optional.

## Subsequent launches

Double-click `Start-Play2Win.bat`, or run `.\start.ps1` from PowerShell in the project folder. To run the commands below directly, activate no shell environment; use the project interpreter:

| Purpose | Command |
| --- | --- |
| Integrated dashboard | `.\.venv\Scripts\python.exe -m play2win.application --mode dashboard` |
| Automation mode | `.\.venv\Scripts\python.exe -m play2win.application --mode automation` |
| Learned AI policy mode | `.\.venv\Scripts\python.exe -m play2win.application --mode ai` |
| Recurrent PPO simulator training | `.\.venv\Scripts\python.exe -m play2win.application --mode train --algorithm recurrent_ppo --timesteps 16384` |
| PPO/DQN benchmark | `.\.venv\Scripts\python.exe -m play2win.application --mode train --benchmark --timesteps 16384` |
| Real-device on-policy training | `.\.venv\Scripts\python.exe -m play2win.application --mode online-train --timesteps 2048` |
| Original Phase 1 live feed | `.\.venv\Scripts\python.exe -m play2win.phase_one_live_feed` |

AI policy mode needs a policy checkpoint; the repository does not include a promoted gameplay policy. Simulator training is not real-phone training. Online training uses real transitions only when a permitted device mode is enabled. The trained score OCR model is included separately from the gameplay policy.

## Dashboard controls

- **Mode** selects heuristic Automation or the loaded AI policy. The banner and active-policy field identify the selected controller.
- **Start**, **Pause / Resume**, and **Stop** control the runner.
- **Hide live video preview (keep stats)** hides only the dashboard preview; capture, automation and metrics continue.
- **End after (minutes)** sets a run time limit; zero means unlimited. Press **Apply** to apply the schedule to an active run.
- **Shut down this computer when timed run ends** is off by default. When enabled, Windows schedules shutdown with 60 seconds to cancel using `shutdown /a`.
- The History tab labels verified score for the last 24 hours, since this program started, and unverified scores separately.
- The custom score range sums both configured phone databases. **Review unverified scores — all phones** steps through retained screenshots for both phones, including a disconnected phone, and saves each correction to its source database.

## Troubleshooting

- If `adb devices -l` shows `unauthorized`, unlock the phone and accept its prompt. If it shows no device, reconnect USB and check USB debugging.
- The capture window is intentionally off-screen; do not bring a scrcpy overlay over your desktop. For a blank feed, check ADB/device status and `logs\play2win.log` for capture initialization errors.
- A confirmed **No Active Contest** notice is dismissed through the detected OK button. Unknown dialogs remain untouched.
- For installation errors, rerun `setup.ps1` from the project folder and read the first reported PowerShell or pip error.
