"""Pattern recurrence analysis from timestamped observations of real Ranked runs."""
from __future__ import annotations

import argparse
import json
import sqlite3
import time
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
BANDS = ((0, 150, "0-149"), (150, 500, "150-499"), (500, 1000, "500-999"),
         (1000, 1501, "1000-1500"), (1501, 10**9, "1501+"))
GATE_JUMP_PX = 100.0
GEOMETRY_TOLERANCE = .025


def _sequences(db: sqlite3.Connection,cutoff:float|None=None) -> dict[int, tuple[int, list[tuple[float, float]]]]:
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
          AND (? IS NULL OR a.started_at>=?)
          AND o.state='playing' AND o.obstacle_x IS NOT NULL
        ORDER BY o.attempt_id, o.ts_capture
    """,(cutoff,cutoff))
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


def _risk_calibration(db:sqlite3.Connection,cutoff:float|None)->dict:
    """Compare geometric danger index with observed near-gate outcomes.

    A frame enters the calibration only when an obstacle passage or shield/death
    event follows within 1.5 s. This avoids treating uneventful mid-flight frames
    as successful gate traversals.
    """
    where=" AND a.started_at>=?" if cutoff is not None else ""
    params=(cutoff,) if cutoff is not None else ()
    frames=db.execute("""
      SELECT f.attempt_id,f.timestamp,f.risk,f.state,f.player_x,f.obstacle_x
      FROM frames f JOIN attempts a ON a.id=f.attempt_id
      WHERE a.mode='ranked' AND a.status='complete'
        AND json_extract(a.controller_json,'$.risk_model')='geometric_clearance_v2'
        AND f.risk IS NOT NULL
    """+where+" ORDER BY f.attempt_id,f.timestamp",params).fetchall()
    if not frames:
        return {"model":"geometric_clearance_v2","labeled_frames":0,"bins":[],
                "note":"No completed attempts have yet been recorded with the new risk model."}
    ids=sorted({int(r[0]) for r in frames})
    marks=','.join('?' for _ in ids)
    events=db.execute(f"select attempt_id,timestamp,kind from events where attempt_id in ({marks}) and kind in ('obstacle_passed','shield_used','death') order by attempt_id,timestamp",ids).fetchall()
    by_attempt={}
    for aid,ts,kind in events: by_attempt.setdefault(int(aid),[]).append((float(ts),str(kind)))
    buckets={i:{"frames":0,"collisions":0,"passages":0} for i in range(10)}
    for aid,ts,risk,state,player_x,obstacle_x in frames:
        # Ignore menus, death screens and mid-flight frames that have no
        # upcoming gate geometry; those otherwise inherit the later death
        # event and badly bias the apparent risk calibration.
        if state!="playing" or player_x is None or obstacle_x is None:
            continue
        gap_x=float(obstacle_x)-float(player_x)
        if gap_x < -20.0 or gap_x > 300.0:
            continue
        nearby=[kind for event_ts,kind in by_attempt.get(int(aid),()) if 0<=event_ts-float(ts)<=1.5]
        collision=any(k in ('shield_used','death') for k in nearby)
        passage='obstacle_passed' in nearby
        if not collision and not passage: continue
        b=max(0,min(9,int(float(risk)*10)))
        buckets[b]['frames']+=1
        buckets[b]['collisions']+=int(collision)
        buckets[b]['passages']+=int(passage)
    return {"model":"geometric_clearance_v2","labeled_frames":sum(x['frames'] for x in buckets.values()),
            "label_window_seconds":1.5,"bins":[{"risk_low":i/10,"risk_high":(i+1)/10,
              **v,"observed_collision_fraction":round(v['collisions']/v['frames'],4) if v['frames'] else None,
              "observed_passage_fraction":round(v['passages']/v['frames'],4) if v['frames'] else None}
              for i,v in buckets.items() if v['frames']>=10],
            "note":"Outcome fractions are observational and frames within one attempt are correlated; do not read them as independent probabilities."}


def analyze(db_path: Path,since_hours:int|None=None) -> dict:
    db = sqlite3.connect(f"file:{db_path.resolve().as_posix()}?mode=ro", uri=True)
    db.execute("PRAGMA query_only=ON")
    cutoff=time.time()-int(since_hours)*3600 if since_hours is not None else None
    attempts = _sequences(db,cutoff)
    time_filter=" AND started_at>=?" if cutoff is not None else ""
    time_params=(cutoff,) if cutoff is not None else ()
    verified_count, max_score = db.execute(
        "SELECT count(*), coalesce(max(score),0) FROM attempts "
        "WHERE mode='ranked' AND status='complete' AND score_verified=1"+time_filter,
        time_params).fetchone()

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
                            AND score_verified=1 AND score>=? AND score<?"""+time_filter, (lo, hi)+time_params).fetchone()
        orb_bands[label] = {"attempts": row[0], "mean_collected_green_orbs": row[1],
                            "min": row[2], "max": row[3]}

    report = {
        "source": "full-rate SQLite observations from completed, score-verified Ranked attempts",
        "window_hours":since_hours,
        "risk_index_calibration":_risk_calibration(db,cutoff),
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
            (f"The highest score-verified recording in this window is {int(max_score)}, so the claimed 1500-score cutoff is not covered."
             if int(max_score)<1500 else "This window contains at least one score-verified recording at or above 1500."),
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
    parser.add_argument("--since-hours",type=int,default=None,help="Limit analysis to attempts started within this many recent hours")
    args = parser.parse_args()
    report = analyze(Path(args.db),args.since_hours)
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
