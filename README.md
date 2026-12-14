# Play2Win — automation and reinforcement-learning gameplay agent

One application, two preserved systems:

1. **Automation** — ADB control of the Redmi Note 9 Pro, scrcpy screen capture, OpenCV perception, a physics/risk controller, attempt lifecycle, score audit and SQLite history.
2. **AI** — a calibrated Gymnasium simulator, PPO / Recurrent PPO / DQN training, checkpoint evaluation and promotion, plus a real-device Gymnasium bridge that collects on-policy rollouts through the *same* perception and action layer as automation.

The dashboard can run either, and reports which one is actually in control.

## What was broken, and what was fixed

| Problem | Effect | Fix |
| --- | --- | --- |
| The scrcpy mirror covered the desktop and desktop capture failed when other windows overlapped it | The user could not work on the computer during automation, and perception could read another app's pixels | The integrated dashboard now starts scrcpy off-screen and captures its window directly with Windows Graphics Capture by HWND. It does not scan the desktop, and the live view is received without an on-screen mirror overlay (`screen_capture.py`). The standalone Phase 1 viewer remains an explicitly visible preview. |
| The screen classifier fell back to `PLAYING` at 0.35 confidence | Menus and loading screens were treated as gameplay | A `PLAYING` frame must contain the detected craft, otherwise it is `LOADING` (`game_screen_vision.py`) |
| Craft detection used a 3×3 opening on a 442×982 capture where the craft is a 3–5 px line; the state streak also forced `UNKNOWN` whenever the state flickered | The craft was found in only ~26% of real gameplay frames, so gap/distance/velocity were mostly defaults and the agent played blind | 2×2 closing instead of opening, relaxed size bounds, craft restricted to the left third, streak gate limited to ambiguous screens, wider wall tolerance, gaps inferred when only one pillar is visible, 150 ms gap persistence |
| Ranked automation was blocked by a config flag | The runner could never send an input | The dashboard has an explicit runtime authorization control; the downloadable example config keeps Ranked input disabled by default |
| Simulator spawned gaps at random screen positions with ~12 steps to reach them | Every policy died at the first gate; training produced zero-passage models | Gate sequence aligned to the craft, bounded reachable gap shifts, per-episode difficulty reset, sparse+dense reward (`game_simulator.py`) |
| Promotion accepted any strict improvement, and evaluation used 5 episodes | A 1-gate noise difference promoted a checkpoint (1.2 → 1.8) | 30-episode evaluation with std/min/max, and a margin gate (≥2 gates, or ≥2× with ≥1 gate) |
| `gap_top/gap_bottom` were already normalized fractions but calibration divided them by frame height again | Gap size collapsed to 0.16 of the screen | Corrected unit handling in `calibrate()` |
| Reward allowed a 1800-step hover with 0 passages for +18 reward | Reward hacking: the agent learned to survive without playing | Time cost, alignment shaping, passage/death reward, 900-step cap |
| The promotion slot could hold PPO but the loader only built RecurrentPPO | "AI mode" failed to load the promoted checkpoint | Algorithm-aware `PolicyWrapper.load` |
| Simulator and device encoded velocity/acceleration at different scales (0.6× and 0.1×) | A sim-trained policy saw inputs it never trained on | One shared observation contract in `rl.scene_observation` and `device_env` |
| Ranked verification rejected any menu containing the word "PRACTICE" | Real-device training could never start | Verify `RANKED` is visible and Practice is not reported selected; the calibrated Ranked button coordinate is still the only tap |

## Setup

Windows 10/11, Python 3.13 with the `py` launcher, an Android phone with USB debugging, and access to this public repository.

For a fresh download, install Python 3.13, connect and unlock the phone, then run `Start-Play2Win.bat` from the project folder. On first launch the included `setup.ps1` creates the virtual environment, installs `requirements.txt`, installs the pinned scrcpy build under `tools\scrcpy`, and uses ADB from `PATH` or offers to download Android Platform-Tools directly from Google. That download requires you to type `YES` to accept Google's Android SDK terms. Setup creates the ignored local `config.json` from the tracked `config.example.json`; it does not overwrite an existing local config.

To run setup explicitly instead of using the launcher:

```powershell
.\setup.ps1
```

The app identifies the connected device through ADB and reads its actual screen geometry; the Redmi Note 9 Pro is the tested phone. If `adb` or `scrcpy` are installed elsewhere, configure `adb_path` or `scrcpy_path` in your local `config.json`.

The example configuration has `auto_start=false` and Ranked input disabled. The dashboard opens without sending game input. Click **START** and enable Ranked input only if the game's rules permit automated play.

## The three run commands

```powershell
# 1. Integrated dashboard
.\.venv\Scripts\python.exe -m play2win
.\.venv\Scripts\python.exe -m play2win.application --mode dashboard

# 2. Automation only (heuristic controller)
.\.venv\Scripts\python.exe -m play2win.application --mode automation

# 3. AI training only (calibrated simulator)
.\.venv\Scripts\python.exe -m play2win.application --mode train --algorithm recurrent_ppo --timesteps 16384
```

Additional entry points:

```powershell
# AI policy only (needs a promoted checkpoint)
.\.venv\Scripts\python.exe -m play2win.application --mode ai

# Compare all three algorithms
.\.venv\Scripts\python.exe -m play2win.application --mode train --benchmark --timesteps 16384

# Real-device on-policy training through the Gym bridge
.\.venv\Scripts\python.exe -m play2win.application --mode online-train --timesteps 2048

# The original Phase 1 live feed
.\.venv\Scripts\python.exe -m play2win.phase_one_live_feed
```

## Modes

- **Automation (Ranked)** — heuristic physics/risk controller with ADB input, popup recovery, game restart, and score auditing.
- **AI (Ranked, learned policy)** — loaded PPO-family policy chooses WAIT/TAP. If no checkpoint loads, AI mode refuses to start rather than silently running the heuristic.

The Control tab changes the active mode immediately. The selected mode and active action policy are shown on the dashboard. Ranked taps require the checkbox confirming that the game rules permit automation. Checking it sets and saves both authorization flags together; unchecking it disables Ranked taps. Practice is never selected.

History includes every configured phone database, even when a phone is disconnected. The custom Ranked score range sums the selected time window across those phones. The unverified-score review queue combines retained screenshots, labels each item with its source phone, and saves corrections only to that phone's database.

When OCR identifies the exact **No Active Contest** notice, the runner taps its detected OK button. If the color-based button detector misses it, the known centered OK-button position is used only for that exact recognized notice; unknown dialogs remain untouched. Each recovery tap and target source is logged.

## Desktop use during automation

The integrated dashboard starts scrcpy off-screen and receives frames from its window through Windows Graphics Capture. It does not capture or scan your desktop, and the phone mirror does not cover other applications. You can use or switch between PC apps while phone automation continues. The dashboard preview is separate; hiding it stops only preview updates. The standalone Phase 1 live feed remains a visible diagnostic preview.

## Dashboard

Three tabs:

- **Control** — live phone feed, ADB device, game state, mode, authorization, START / PAUSE / STOP, attempt limits, player/velocity/shields/score/risk/current action, attempt time, passages, FPS and processing latency. The preview starts hidden. **Hide live video preview (keep stats)** removes the dashboard video widget and stops sending preview frames to Tk; phone capture, automation and dashboard statistics continue. Uncheck it to show the preview again.
- **AI & training** — active policy and checkpoint, real-device transition count, best algorithm, simulator training steps, gradient updates, best evaluation passages/reward, promotion timestamp, and Start / Stop training plus Reload policy.
- **History** — verified score audit, attempts, best/average score, orbs, collisions, and the live log. Attempts with no retained score screenshot are excluded from manual review and review counts; their score remains unverified and is never added to verified totals.

## AI pipeline

- Observation (13 values): player y, vertical velocity, acceleration, orientation, gap centre, gap width, obstacle distance, obstacle speed, shields, blue-orb progress, power-up active, previous action, confidence.
- Actions: `WAIT` (0), `TAP` (1).
- Reward: per-passage +1, death −1, green orb +0.25, blue-orb progress +0.15, power-up +0.35, short time cost, and dense alignment shaping — all computed from detected events, never from OCR alone.
- Algorithms: PPO, Recurrent PPO (LSTM, episode-scoped state), DQN, trained with real Stable-Baselines3 updates in the calibrated simulator; Recurrent PPO from real-device rollouts via `android_game_environment.py`.
- Promotion: a candidate is copied to `checkpoints/gameplay/active/policy.zip` only when it beats the recorded best evaluation (`active/best.json`). The dashboard reloads it after training.

## Data, models and logs

- `data/play2win.sqlite3` — created locally for attempts, frames, events, observations, annotation labels and real-device RL transitions.
- `data/results/`, `data/observation_images/` — created locally for score screenshots and sampled frames.
- `checkpoints/gameplay/<algorithm>_sim_<stamp>/` — created by training for rollouts, models and evaluations. A promoted gameplay policy is not included; train one before using AI policy mode.
- `checkpoints/ocr/` — the promoted manual-review score CNN and active pointer are included. Personal SQLite history, screenshots and review data are not distributed.
- `logs/` — created locally for runtime and training logs.

## Included score OCR model

The promoted score CNN and `active_manual_review.json` pointer are included so score OCR is available after setup. Its saved training metadata reports 1,740 corrected scores from 1,470 attempts and held-out validation of 99.74% digit accuracy / 99.66% full-score accuracy across 294 attempts. These are validation-set results, not a guarantee for every device or score image. The personal database and review screenshots are not included.

## Historical measured results (2026-12-07; not a current performance guarantee)

Simulator benchmark, **equal 100,096-step budget per algorithm**, evaluation over **30 deterministic episodes** (fixed seeds 900–929). These are historical local results; the benchmark JSON and trained gameplay-policy checkpoint are not bundled in this source-only repo.

| Algorithm | Mean passages | Std | Min–max | Mean steps | Updates | Train time | Promoted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **PPO** | **4.53** | 4.02 | 1–18 | 105.0 | 1,955 | 260 s | **yes** (1.80 → 4.53) |
| Recurrent PPO | 3.17 | 2.42 | 1–11 | 79.2 | 1,950 | 248 s\* | no (below the active PPO) |
| DQN | 2.23 | 3.14 | 0–11 | 61.4 | 24,872 | 201 s | no (below the active PPO) |

\* The Recurrent PPO run was interrupted at 86,016 steps when the machine's session ended; it was resumed from its own rollout checkpoint to 100,096 steps. The 248 s covers the resumed segment only, not the first 86k steps.

**Promotion gate.** A candidate replaces `active/policy.zip` only if it beats the recorded best by **≥ 2.0 mean passages**, or by **≥ 2× with a gain of ≥ 1.0 passage**. A single-gate difference is noise at this variance, so candidates at 3.17 and 2.23 were refused even though they are better than the 1.8 checkpoint they followed. The active PPO checkpoint (4.53) is the only model promoted by this rule.

A hand-written oracle controller reaches 9.6 passages on the same environment, so the simulator is passable; the remaining gap is policy quality, not physics. It is still not a good player.

Live device runs:

- **Automation**: the recorded Dec 7 run lasted 80 s and included attempts 197–199. Attempt 198 survived 19.5 s and scored a verified **82** (three independent result-frame readings agreed). That old run used an app relaunch after a try; the current controller taps Retry in place and relaunches only in ad recovery.
- **AI mode, after the long training run**: the promoted 4.53-passage PPO drove four attempts of 10–18 s on the phone and scored **0, 0, 0, unreadable**. The simulator improvement did **not** transfer.
- **Perception fix, measured on the phone**: the craft is now detected in 100% of frames classified `playing`, and obstacle gaps rose from **9%** of gameplay frames before the fix to **41%** in the best run (13–41% across runs, depending on how often a pillar is on screen). Velocity is therefore available continuously; distance is only available when a pillar is visible.
- **Still not transfer-ready**: gaps and distance are missing on a large share of frames, and the policy was trained in a simulator where a gate is always present. The AI still has not scored on the phone.
- **Real-device training**: `--mode online-train --timesteps 128` completed 128 real transitions and 5 Recurrent PPO gradient updates in 57 s, writing `rl_transitions_live`.
- **Capture**: real 442x982 frames of the 1080x2400 phone; 8–25 FPS while torch training ran on the same CPU.
- **Perception on the live phone**: `menu`, `countdown`, `playing`, `revive`, `failed_prompt`, `game_over`, `popup` all observed, with player, gap, shields and orbs detected on captured gameplay frames.

## Limitations

The gameplay and simulator figures below are historical measurements from Dec 7, 2026. They predate later controller updates and should not be read as current phone performance. The benchmark artifacts and gameplay-policy checkpoint referenced in the historical results are not bundled in this source-only repo.

- **Policy strength is moderate in the simulator, poor on the phone.** 4.53 mean passages (max 18) is real progress over 1.8, but the variance is huge (std 4.02) and on the phone the AI still scored 0. Real-game training collected only 128 transitions.
- **The sim-to-real failure is perceptual.** Obstacle gaps are detected in only 14% of live playing frames, so the policy usually receives default gap values; improving gap extraction is the highest-value next step, ahead of more training.
- **Recurrent PPO was not judged at a fair budget before.** At 100k steps it reaches 3.17 ± 2.42, below PPO, and it trains ~6× slower per simulated step. It remains the better-matched algorithm for a momentum game in principle, but this is the measured result.
- **FPS and latency numbers were measured while training competed for the same CPU.** Idle-machine figures were not re-measured.
- **Automated test coverage is limited.** The repo contains a popup-ad unit test; device capture, Ranked recovery, ads and network error handling still need live-device validation when those states occur.
- The simulator is calibrated from recorded play but is **not** the game; simulator results are explicitly not phone evidence.
