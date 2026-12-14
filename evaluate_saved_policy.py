"""Temporary: play a checkpoint in AI mode for N attempts and report verified scores.

Swaps checkpoints/gameplay/active/policy.zip for the run and restores the
original afterwards, so the promoted slot is never left changed by accident.
"""
from __future__ import annotations

import json
import shutil
import sqlite3
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

policy = ROOT / "checkpoints/gameplay/active/policy.zip"
source = Path(sys.argv[1]).resolve()
wanted = int(sys.argv[2]) if len(sys.argv) > 2 else 6
max_seconds = float(sys.argv[3]) if len(sys.argv) > 3 else 420.0
backup = ROOT / "checkpoints/gameplay/active/policy.saved.zip"

if not source.exists():
    raise SystemExit(f"missing checkpoint: {source}")

cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
cfg["auto_start"] = False
db_path = ROOT / cfg.get("database", "data/play2win.sqlite3")

shutil.copy2(policy, backup)
shutil.copy2(source, policy)
print(f"evaluating {source.name} for up to {wanted} attempts", flush=True)

from play2win.gameplay_runner import AgentRunner

db = sqlite3.connect(db_path)
start_id = db.execute("select coalesce(max(id),0) from attempts").fetchone()[0]
db.close()

runner = AgentRunner(cfg)
runner.set_runtime_mode("ai")
runner.start()
t0 = time.time()
scores = []
try:
    while time.time() - t0 < max_seconds and len(scores) < wanted:
        for update in runner.drain_updates():
            log = update.get("log", "")
            if any(k in log for k in ("Attempt", "score", "AI", "policy")):
                print("LOG:", log, flush=True)
        db = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
        rows = db.execute("select id,score from attempts where id>? and score_verified=1 "
                          "and score is not null order by id", (start_id,)).fetchall()
        db.close()
        scores = [s for _, s in rows]
        time.sleep(0.5)
finally:
    runner.close()
    shutil.copy2(backup, policy)
    backup.unlink()
    print("restored active policy", flush=True)

print(json.dumps({"checkpoint": source.name, "attempts": len(scores), "scores": scores,
                  "mean": (sum(scores) / len(scores)) if scores else None,
                  "max": max(scores) if scores else None,
                  "zeros": sum(1 for s in scores if s == 0)}, indent=2))
