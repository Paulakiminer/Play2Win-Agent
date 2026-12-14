# Play2Win implementation status

Status is evidence-based. Simulator training is not real-phone performance.

## Both programs preserved
- [x] Original automation pipeline kept: `android_device.py`, `screen_capture.py`, `game_screen_vision.py`, `popup_handler.py`, `player_physics.py`, `predictive_controller.py`, `gameplay_runner.py`, `attempt_database.py`.
- [x] Original Phase 1 live feed kept: `python -m play2win.phase_one_live_feed`.
- [x] AI system kept: `game_simulator.py`, `reinforcement_learning.py`, `train_reinforcement_learning.py`, `android_game_environment.py`, `online_device_training.py`.
- [x] Existing database, observations, result screenshots, OCR samples and checkpoints left in place.

## Automation
- [x] Capture cannot feed desktop pixels to vision (always-on-top mirror + occlusion guard).
- [x] Menus and loading screens are no longer classified as gameplay.
- [x] Ranked automation enabled through an explicit developer authorization flag and dashboard checkbox.
- [x] Live run: 3 attempts in 80 s, attempt 198 = 19.5 s with a verified score of 82, revive dismissed, score card read, automatic relaunch and next attempt.
- [ ] Long unattended soak run (hours) with ads and network faults.

## AI
- [x] Simulator calibrated from recorded play with reachable gate geometry and per-episode reset.
- [x] PPO, Recurrent PPO and DQN run real Stable-Baselines3 updates and a reload-verified evaluation.
- [x] Promotion gate writes `checkpoints/gameplay/active/policy.zip` only on a better evaluation.
- [x] Algorithm-aware policy loading (PPO and Recurrent PPO checkpoints both load).
- [x] Shared 13-value observation contract between simulator and device.
- [x] Real-device on-policy training ran: 128 transitions, 5 Recurrent PPO updates, 57 s.
- [x] AI mode drives the phone from the promoted checkpoint (attempt 203 scored 20).
- [x] Equal-budget comparison at 100,096 steps each, 30 deterministic episodes: PPO 4.53 ± 4.02, Recurrent PPO 3.17 ± 2.42, DQN 2.23 ± 3.14.
- [x] Conservative promotion gate (Δ ≥ 2 gates, or ≥ 2× with Δ ≥ 1 gate); only PPO qualified (1.80 → 4.53).
- [ ] Policy quality: 4.53 simulator passages with high variance; still not a competent player.
- [ ] Real-device transfer: the 4.53 checkpoint scored 0 on four phone attempts.
- [ ] Gap extraction in live play (27/189 playing frames, 14%) — the bottleneck before further training.
- [ ] Thousands of real-device rollouts for meaningful online learning.

## Score OCR
- [x] Result-screen score reading with three-frame consensus and explicit rejection of ambiguous 1/7 glyphs.
- [x] Digit CNN trained on 100 verified crops from 64 attempts (`checkpoints/ocr/score_cnn.pt`). Grouped 5-fold cross-validation by attempt: 97.0% digit accuracy, 96.9% full-score accuracy. Digits 4, 7 and 9 have one sample each and are the only misses.

## Verification performed
- [x] Import/compile of every module.
- [x] Dashboard construction and rendering (`auto_start=False`).
- [x] Live ADB connection, game launch, capture, perception, control, scoring, restart and recovery.
- [x] Simulator training for all three algorithms, evaluation, promotion and checkpoint reload.
- [x] Real-device Gym bridge rollout collection.
- [x] 100k-step equal-budget benchmark for all three algorithms with a combined report (`checkpoints/gameplay/benchmark_100k.json`).
- [x] Promotion refusal verified for the two candidates that beat the previous best by less than the margin.
- [ ] No automated unit-test suite; verification was live integration testing.
