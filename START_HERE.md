# Start Play2Win

## One-time setup

1. Connect and unlock the Redmi Note 9 Pro. Accept its USB debugging prompt.
2. Open PowerShell in the project folder (the folder containing `config.json` and `.venv`).
3. Check the connection:

   ```powershell
   adb devices -l
   ```

   The phone must show status `device`.

4. Start the dashboard:

   ```powershell
   .\.venv\Scripts\python.exe -m play2win.main --mode dashboard
   ```

The dashboard opens Play2Win and captures its scrcpy feed off-screen through Windows Graphics Capture. No mirror overlay sits on top of your computer, so you can use other PC apps during automation. The dashboard's live preview is separate and can be hidden while collection continues. The standalone Phase 1 viewer is a visible preview. To install dependencies on a fresh setup:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Available commands

Run these from the project folder:

| Purpose | Command |
| --- | --- |
| Dashboard, current configured mode | `.\.venv\Scripts\python.exe -m play2win.main --mode dashboard` |
| Automation mode | `.\.venv\Scripts\python.exe -m play2win.main --mode automation` |
| Learned AI policy mode | `.\.venv\Scripts\python.exe -m play2win.main --mode ai` |
| Recurrent PPO simulator training | `.\.venv\Scripts\python.exe -m play2win.main --mode train --algorithm recurrent_ppo --timesteps 16384` |
| Benchmark PPO algorithms | `.\.venv\Scripts\python.exe -m play2win.main --mode train --benchmark --timesteps 16384` |
| Real-device on-policy training | `.\.venv\Scripts\python.exe -m play2win.main --mode online-train --timesteps 2048` |
| Original Phase 1 live feed | `.\.venv\Scripts\python.exe -m play2win.phase1` |

AI mode requires a loadable policy checkpoint. Simulator training is not real-phone training. Online training requires a working authorized environment and records real device transitions; it must not be reported as running unless gradient updates are logged.

## Dashboard controls

- **Mode** selects heuristic Automation or the loaded AI policy. The banner and active-policy field identify the selected controller.
- **Start**, **Pause / Resume**, and **Stop** control the runner.
- The live preview starts hidden. **Hide live video preview (keep stats)** removes the dashboard video widget and stops preview-frame updates. Phone capture, automation, and dashboard metrics continue; uncheck it to show the preview. The separate scrcpy capture source stays running.
- **End after (minutes)** sets a run time limit; zero means unlimited. Press **Apply** to save the settings and update a run that is already active.
- **Shut down this computer when timed run ends** is off by default. When enabled, Windows schedules shutdown with 60 seconds to cancel using `shutdown /a`.
- Ranked score history labels distinguish verified points for the last 24 hours, verified points since this application launch, and unreadable or unverified scores.
- Completed attempts without a retained screenshot are removed from the review queue and shown in the excluded count. Their records remain unverified and do not affect verified score totals.

## Troubleshooting

- If ADB reports `unauthorized` or `offline`, unlock the phone, accept the prompt, or reconnect USB.
- Keep **Play2Win Live Feed** visible. The agent refuses frames when another window obscures the feed rather than processing unrelated desktop content.
- A confirmed **No Active Contest** notice is dismissed through the detected OK button. If low-resolution capture misses that button, the agent uses the known centered OK-button position and records the recovery tap. Unknown dialogs remain untouched.
- Check `logs\play2win.log` for device, popup, capture, and recovery errors.
