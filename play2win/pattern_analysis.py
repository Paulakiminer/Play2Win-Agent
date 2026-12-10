"""Pattern recurrence analysis from timestamped observations of real Ranked runs."""
from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
BANDS = ((0, 150, "0-149"), (150, 500, "150-499"), (500, 1000, "500-999"),
         (1000, 1501, "1000-1500"), (1501, 10**9, "1501+"))
GATE_JUMP_PX = 100.0
GEOMETRY_TOLERANCE = .025


def _sequences(db: sqlite3.Connection) -> dict[int, tuple[int, list[tuple[float, float]]]]:
    """Rebuild each attempt's gate sequence from the full-rate observation stream."""
    result: dict[int, tuple[int, list[tuple[float, float]]]] = {}
    current = None
    score = 0
    previous_x = None
    sequence: list[tuple[float, float]] = []

    rows = db.execute("""
        SELECT o.attempt_id, a.score, o.obstacle_x, o.gap_top, o.gap_bottom
        FROM observations AS o JOIN attempts AS a ON a.id=o.attempt_id
        WHERE a.mode='ranked' AND a.status='complete' AND a.score_verified=1
          AND o.state='playing' AND o.obstacle_x IS NOT NULL
        ORDER BY o.attempt_id, o.ts_capture
    """)
    for attempt_id, raw_score, x, top, bottom in rows:
        if attempt_id != current:
            if current is not None:
                result[int(current)] = (score, sequence)
            current = attempt_id
            score = int(raw_score or 0)
            previous_x = None
            sequence = []

        new_gate = previous_x is None or float(x) - previous_x > GATE_JUMP_PX
        if new_gate and top is not None and bottom is not None:
            height = float(bottom) - float(top)
            if .10 <= height <= .35:
                # Repeated gate geometry is still a new obstacle when its x
                # coordinate jumps forward, so preserve it as a separate step.
                sequence.append((round((float(top) + float(bottom)) / 2, 3), round(height, 3)))
        previous_x = float(x)
    if current is not None:
        result[int(current)] = (score, sequence)
    return result


def _same_prefix(a, b, count: int) -> bool:
    return len(a) >= count and len(b) >= count and all(
        abs(a[i][0] - b[i][0]) <= GEOMETRY_TOLERANCE
        and abs(a[i][1] - b[i][1]) <= GEOMETRY_TOLERANCE
        for i in range(count)
    )


def analyze(db_path: Path) -> dict:
    db = sqlite3.connect(f"file:{db_path.resolve().as_posix()}?mode=ro", uri=True)
    db.execute("PRAGMA query_only=ON")
    attempts = _sequences(db)
    verified_count, max_score = db.execute(
        "SELECT count(*), coalesce(max(score),0) FROM attempts "
        "WHERE mode='ranked' AND status='complete' AND score_verified=1"
    ).fetchone()

    candidates = [seq for _, seq in attempts.values() if len(seq) >= 4]
    # Pick the recorded opening that agrees with the most other runs (a medoid),
    # rather than making the oldest attempt the reference by accident.
    reference = max(candidates, key=lambda a: sum(_same_prefix(a, b, 4) for b in candidates), default=[])

    repeatability = {}
    for lo, hi, label in BANDS:
        grouped = [seq for score, seq in attempts.values() if lo <= score < hi]
        by_prefix = {}
        for count in range(1, min(7, len(reference)) + 1):
            eligible = [seq for seq in grouped if len(seq) >= count]
            matches = sum(_same_prefix(seq, reference, count) for seq in eligible)
            by_prefix[str(count)] = {
                "attempts_with_enough_gates": len(eligible),
                "matching_reference_prefix": matches,
                "match_fraction": round(matches / len(eligible), 4) if eligible else None,
            }
        repeatability[label] = by_prefix

    first_four = [
        (aid, score, seq) for aid, (score, seq) in attempts.items()
        if _same_prefix(seq, reference, 4)
    ]
    misses = [
        (aid, score, seq) for aid, (score, seq) in attempts.items()
        if len(seq) >= 4 and not _same_prefix(seq, reference, 4)
    ]
    outcomes = {}
    for label, selected in (("matches_first_four", first_four), ("other_openings", misses)):
        if not selected:
            outcomes[label] = {"attempts": 0, "mean_verified_score": None, "mean_green_orbs": None,
                               "mean_obstacle_passages": None}
            continue
        ids = [aid for aid, _, _ in selected]
        marks = ",".join("?" for _ in ids)
        rows = db.execute(f"""SELECT score,green_orbs,successful_passages FROM attempts
                              WHERE id IN ({marks})""", ids).fetchall()
        outcomes[label] = {
            "attempts": len(rows),
            "mean_verified_score": round(mean(int(r[0] or 0) for r in rows), 2),
            "mean_green_orbs": round(mean(int(r[1] or 0) for r in rows), 3),
            "mean_obstacle_passages": round(mean(int(r[2] or 0) for r in rows), 2),
        }

    orb_bands = {}
    for lo, hi, label in BANDS:
        row = db.execute("""SELECT count(*),round(avg(green_orbs),3),min(green_orbs),max(green_orbs)
                            FROM attempts WHERE mode='ranked' AND status='complete'
                            AND score_verified=1 AND score>=? AND score<?""", (lo, hi)).fetchone()
        orb_bands[label] = {"attempts": row[0], "mean_collected_green_orbs": row[1],
                            "min": row[2], "max": row[3]}

    report = {
        "source": "full-rate SQLite observations from completed, score-verified Ranked attempts",
        "method": {"new_gate_detection": f"next-obstacle x jumps forward by more than {GATE_JUMP_PX:.0f} capture pixels",
                   "geometry": "normalized gap center and width; both within 0.025 of reference",
                   "reference_selection": "recorded 4-gate opening matching the most other openings",
                   "attempts_with_sequence": len(attempts)},
        "verified_ranked_attempts": int(verified_count),
        "max_verified_score": int(max_score),
        "reference_first_gates": [{"center": c, "width": w} for c, w in reference[:8]],
        "repeatability_by_score_and_prefix_length": repeatability,
        "opening_match_outcomes": outcomes,
        "collected_green_orbs_by_score": orb_bands,
        "limits": [
            "The highest score-verified recording is 958, so the claimed 1500-score cutoff is not covered.",
            "Green-orb totals record collections, not complete spawned groups; they cannot verify the five-orb spawn claim.",
            "The opening-match outcome comparison is observational; it does not prove that the pattern caused the score difference.",
            "Gap sequences come from vision detections; missed walls and temporary gap carry-forward can affect the inferred sequence.",
        ],
    }
    db.close()
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default=str(ROOT / "data" / "play2win.sqlite3"))
    parser.add_argument("--out", default=str(ROOT / "data" / "reports" / "obstacle_patterns.json"))
    args = parser.parse_args()
    report = analyze(Path(args.db))
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
