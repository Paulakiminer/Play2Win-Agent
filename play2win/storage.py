"""SQLite attempt history and compact per-frame telemetry."""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

def export_observation_dataset_readonly(db_path,path):
    """Export committed observations without starting/migrating AttemptStore."""
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    c=sqlite3.connect(f'file:{Path(db_path).resolve().as_posix()}?mode=ro',uri=True); c.row_factory=sqlite3.Row
    with path.open('w',encoding='utf-8') as f:
        for row in c.execute('select * from observations order by id'):
            obj=dict(row); obj['orbs']=json.loads(obj.pop('orbs_json')); f.write(json.dumps(obj,ensure_ascii=False,separators=(',',':'))+'\n')
    labels=path.with_name(path.stem+'_labels.jsonl')
    with labels.open('w',encoding='utf-8') as f:
        for row in c.execute('select * from annotation_labels order by id'):
            obj=dict(row); obj['value']=json.loads(obj.pop('value_json')) if obj['value_json'] is not None else None; f.write(json.dumps(obj,ensure_ascii=False,separators=(',',':'))+'\n')
    c.close(); return path,labels


class AttemptStore:
    def __init__(self, path: str | Path):
        self.path=Path(path)
        self.path.parent.mkdir(parents=True,exist_ok=True)
        self.db=sqlite3.connect(self.path,check_same_thread=False)
        self.db.row_factory=sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS attempts(
          id INTEGER PRIMARY KEY AUTOINCREMENT, started_at REAL NOT NULL, ended_at REAL,
          score INTEGER, duration_s REAL, max_speed REAL, green_orbs INTEGER DEFAULT 0,
          blue_orbs INTEGER DEFAULT 0, collisions INTEGER DEFAULT 0, shields_used INTEGER DEFAULT 0,
          successful_passages INTEGER DEFAULT 0, cause TEXT, controller_json TEXT, status TEXT NOT NULL DEFAULT 'running',
          mode TEXT NOT NULL DEFAULT 'ranked', result_image_path TEXT);
        CREATE TABLE IF NOT EXISTS frames(
          id INTEGER PRIMARY KEY AUTOINCREMENT, attempt_id INTEGER NOT NULL, timestamp REAL NOT NULL,
          state TEXT, player_x REAL, player_y REAL, velocity REAL, acceleration REAL,
          obstacle_x REAL, gap_top REAL, gap_bottom REAL, shields INTEGER, score INTEGER,
          action TEXT, risk REAL, processing_ms REAL,
          FOREIGN KEY(attempt_id) REFERENCES attempts(id));
        CREATE TABLE IF NOT EXISTS events(
          id INTEGER PRIMARY KEY AUTOINCREMENT, attempt_id INTEGER, timestamp REAL NOT NULL,
          kind TEXT NOT NULL, detail TEXT, FOREIGN KEY(attempt_id) REFERENCES attempts(id));
        CREATE INDEX IF NOT EXISTS events_kind_attempt_idx ON events(kind,attempt_id);
        CREATE TABLE IF NOT EXISTS tap_actions(
          id INTEGER PRIMARY KEY AUTOINCREMENT, attempt_id INTEGER NOT NULL,
          chosen_at REAL NOT NULL, submitted_at REAL, completed_at REAL,
          status TEXT NOT NULL, latency_ms REAL, reason TEXT NOT NULL DEFAULT '',
          context_json TEXT NOT NULL DEFAULT '{}', error TEXT,
          FOREIGN KEY(attempt_id) REFERENCES attempts(id));
        CREATE INDEX IF NOT EXISTS tap_actions_attempt_status_idx ON tap_actions(attempt_id,status);
        CREATE INDEX IF NOT EXISTS tap_actions_chosen_idx ON tap_actions(chosen_at);
        CREATE TABLE IF NOT EXISTS control_decisions(
          id INTEGER PRIMARY KEY AUTOINCREMENT, attempt_id INTEGER NOT NULL,
          chosen_at REAL NOT NULL, action TEXT NOT NULL, tap_action_id INTEGER,
          context_json TEXT NOT NULL, FOREIGN KEY(attempt_id) REFERENCES attempts(id),
          FOREIGN KEY(tap_action_id) REFERENCES tap_actions(id));
        CREATE INDEX IF NOT EXISTS control_decisions_time_idx ON control_decisions(chosen_at);
        CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS observations(id INTEGER PRIMARY KEY AUTOINCREMENT,attempt_id INTEGER,ts_capture REAL NOT NULL,screen_w INTEGER NOT NULL,screen_h INTEGER NOT NULL,capture_w INTEGER,capture_h INTEGER,state TEXT,confidence REAL,player_x REAL,player_y REAL,velocity REAL,acceleration REAL,orientation REAL,obstacle_x REAL,gap_top REAL,gap_bottom REAL,obstacle_speed REAL,shields INTEGER,blue_progress REAL,power_active INTEGER,orbs_json TEXT NOT NULL,image_path TEXT,processing_ms REAL NOT NULL,FOREIGN KEY(attempt_id) REFERENCES attempts(id));
        CREATE INDEX IF NOT EXISTS observation_time_idx ON observations(ts_capture);
        CREATE TABLE IF NOT EXISTS annotation_labels(id INTEGER PRIMARY KEY AUTOINCREMENT,observation_id INTEGER,attempt_id INTEGER,ts_created REAL NOT NULL,kind TEXT NOT NULL,field TEXT,value_json TEXT,corrected INTEGER NOT NULL DEFAULT 0,note TEXT,FOREIGN KEY(observation_id) REFERENCES observations(id));
        CREATE INDEX IF NOT EXISTS frame_attempt_idx ON frames(attempt_id,timestamp);
        """)
        self._observation_buffer=[]
        obs_columns={row[1] for row in self.db.execute("PRAGMA table_info(observations)")}
        for col in ("capture_w","capture_h","velocity","acceleration","image_path"):
            if col not in obs_columns:self.db.execute(f"ALTER TABLE observations ADD COLUMN {col} INTEGER")
        columns={row[1] for row in self.db.execute("PRAGMA table_info(attempts)")}
        if "successful_passages" not in columns:
            self.db.execute("ALTER TABLE attempts ADD COLUMN successful_passages INTEGER DEFAULT 0")
        if "mode" not in columns:
            self.db.execute("ALTER TABLE attempts ADD COLUMN mode TEXT NOT NULL DEFAULT 'practice'")
        if "score_verified" not in columns:
            self.db.execute("ALTER TABLE attempts ADD COLUMN score_verified INTEGER NOT NULL DEFAULT 0")
        if "score_source" not in columns:
            self.db.execute("ALTER TABLE attempts ADD COLUMN score_source TEXT")
        if "result_image_path" not in columns:
            self.db.execute("ALTER TABLE attempts ADD COLUMN result_image_path TEXT")
        self.db.execute("UPDATE attempts SET score_source='legacy_unverified' WHERE score IS NOT NULL AND score_source IS NULL")
        # A forced desktop close can interrupt Python before its worker finalizer
        # runs. Carry those rows forward as interrupted, never as live attempts.
        self.db.execute("UPDATE attempts SET ended_at=COALESCE(ended_at,started_at),status='interrupted',cause=COALESCE(cause,'process_interrupted') WHERE status='running'")
        self.db.commit()

    def start_attempt(self, params: dict, mode: str = "ranked") -> int:
        if mode not in ("ranked","practice","observation"):
            raise ValueError(f"Unsupported game mode: {mode}")
        cur=self.db.execute("INSERT INTO attempts(started_at,controller_json,mode) VALUES(?,?,?)",(time.time(),json.dumps(params),mode))
        self.db.commit(); return int(cur.lastrowid)

    def frame(self, attempt_id: int, scene, motion, action: str, risk: float, processing_ms: float):
        gap=scene.gap or (None,None)
        self.db.execute("INSERT INTO frames(attempt_id,timestamp,state,player_x,player_y,velocity,acceleration,obstacle_x,gap_top,gap_bottom,shields,score,action,risk,processing_ms) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
          (attempt_id,time.time(),scene.state.value,scene.player[0] if scene.player else None,scene.player[1] if scene.player else None,
           motion.velocity,motion.acceleration,scene.next_obstacle_x,gap[0],gap[1],scene.shields,scene.score,action,risk,processing_ms))

    def event(self, attempt_id: int | None, kind: str, detail: str = ""):
        self.db.execute("INSERT INTO events(attempt_id,timestamp,kind,detail) VALUES(?,?,?,?)",(attempt_id,time.time(),kind,detail))
        self.db.commit()

    def tap_action_chosen(self,attempt_id:int,chosen_at:float,reason:str,context:dict|None=None)->int:
        cur=self.db.execute("insert into tap_actions(attempt_id,chosen_at,status,reason,context_json) values(?,?,?,?,?)",
                             (int(attempt_id),float(chosen_at),'chosen',str(reason)[:300],json.dumps(context or {},separators=(',',':'))))
        self.db.commit(); return int(cur.lastrowid)

    def tap_action_update(self,action_id:int,status:str,*,submitted_at:float|None=None,
                          completed_at:float|None=None,latency_ms:float|None=None,error:str|None=None):
        if status not in ('submitted','completed','skipped','failed'):
            raise ValueError(f'Unsupported tap action status: {status}')
        self.db.execute("update tap_actions set status=?,submitted_at=coalesce(?,submitted_at),completed_at=coalesce(?,completed_at),latency_ms=coalesce(?,latency_ms),error=coalesce(?,error) where id=?",
                        (status,submitted_at,completed_at,latency_ms,str(error)[:500] if error else None,int(action_id)))
        self.db.commit()

    def tap_delivery_stats(self,hours:int=24)->dict:
        cut=time.time()-max(1,int(hours))*3600
        row=self.db.execute("select count(*) chosen,sum(submitted_at is not null) submitted,sum(status='completed') completed,sum(status='skipped') skipped,sum(status='failed') failed,avg(case when status='completed' then latency_ms end) mean_latency_ms from tap_actions where chosen_at>=?",(cut,)).fetchone()
        return {"window_hours":int(hours),"chosen":int(row['chosen'] or 0),"submitted":int(row['submitted'] or 0),"completed":int(row['completed'] or 0),"skipped":int(row['skipped'] or 0),"failed":int(row['failed'] or 0),"mean_latency_ms":round(float(row['mean_latency_ms'] or 0),2)}

    def control_decision(self,attempt_id:int,chosen_at:float,action:str,context:dict,
                         tap_action_id:int|None=None):
        if action not in ('tap','wait'):
            raise ValueError(f'Unsupported controller action: {action}')
        self.db.execute("insert into control_decisions(attempt_id,chosen_at,action,tap_action_id,context_json) values(?,?,?,?,?)",
                        (int(attempt_id),float(chosen_at),action,tap_action_id,json.dumps(context,separators=(',',':'))))
        self.db.commit()

    def trajectory_examples(self,hours:int=24,limit:int=20000)->list[dict]:
        cut=time.time()-max(1,int(hours))*3600
        rows=self.db.execute("""
          SELECT d.action,d.context_json,d.attempt_id,a.score,a.score_verified,a.successful_passages,
                 a.duration_s,t.status AS tap_status
          FROM control_decisions d
          JOIN attempts a ON a.id=d.attempt_id
          LEFT JOIN tap_actions t ON t.id=d.tap_action_id
          WHERE d.chosen_at>=? AND a.mode='ranked' AND a.status='complete'
            AND (a.score_verified=1 OR a.successful_passages>0)
            AND (d.action='wait' OR t.status='completed')
          ORDER BY d.chosen_at DESC LIMIT ?
        """,(cut,max(1,int(limit)))).fetchall()
        return [dict(row) for row in rows]

    def observation(self,attempt_id:int|None,timestamp:float,frame_shape,scene,processing_ms:float,device_resolution=None,motion=None,image_path=None):
        ch,cw=frame_shape[:2]
        w,h=device_resolution if device_resolution else (cw,ch)
        orbs=[{"x":float(o.x),"y":float(o.y),"kind":o.kind,"radius":float(o.radius),"confidence":float(o.confidence),"track_id":o.track_id} for o in scene.orbs]
        p=scene.player
        self._observation_buffer.append((attempt_id,float(timestamp),int(w),int(h),int(cw),int(ch),scene.state.value,float(scene.confidence),p[0] if p else None,p[1] if p else None,getattr(motion,'velocity',None),getattr(motion,'acceleration',None),scene.orientation,scene.next_obstacle_x,scene.gap[0] if scene.gap else None,scene.gap[1] if scene.gap else None,scene.obstacle_speed,scene.shields,scene.blue_progress,int(bool(scene.power_active)),json.dumps(orbs,separators=(",",":")),str(image_path) if image_path else None,float(processing_ms)))
        if len(self._observation_buffer)>=60:self.flush_observations()

    def flush_observations(self):
        if not self._observation_buffer:return
        self.db.executemany("insert into observations(attempt_id,ts_capture,screen_w,screen_h,capture_w,capture_h,state,confidence,player_x,player_y,velocity,acceleration,orientation,obstacle_x,gap_top,gap_bottom,obstacle_speed,shields,blue_progress,power_active,orbs_json,image_path,processing_ms) values(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",self._observation_buffer)
        self._observation_buffer.clear(); self.db.commit()

    def label(self,observation_id:int|None,attempt_id:int|None,kind:str,field:str|None=None,value=None,corrected:bool=False,note:str=""):
        self.flush_observations()
        self.db.execute("insert into annotation_labels(observation_id,attempt_id,ts_created,kind,field,value_json,corrected,note) values(?,?,?,?,?,?,?,?)",(observation_id,attempt_id,time.time(),kind,field,json.dumps(value,ensure_ascii=False),int(corrected),note)); self.db.commit()

    def transition_count(self):
        """Real-device RL transitions recorded by the Gym bridge, if any."""
        try: return int(self.db.execute("select count(*) from rl_transitions_live").fetchone()[0])
        except sqlite3.Error: return 0

    def observation_stats(self):
        self.flush_observations()
        row=self.db.execute("select count(*) n,min(ts_capture) first_ts,max(ts_capture) last_ts,avg(processing_ms) avg_ms from observations").fetchone()
        return {"observation_frames":row["n"],"observation_first_ts":row["first_ts"],"observation_last_ts":row["last_ts"],"observation_avg_ms":round(row["avg_ms"] or 0,2)}

    def latest_observation_id(self):
        self.flush_observations(); row=self.db.execute("select id from observations order by id desc limit 1").fetchone()
        return int(row[0]) if row else None

    def export_dataset(self,path):
        self.flush_observations(); path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('w',encoding='utf-8') as f:
            for row in self.db.execute("select * from observations order by id"):
                obj=dict(row); obj['orbs']=json.loads(obj.pop('orbs_json')); f.write(json.dumps(obj,ensure_ascii=False,separators=(',',':'))+'\n')
        events_path=path.with_name(path.stem+'_labels.jsonl')
        with events_path.open('w',encoding='utf-8') as f:
            for row in self.db.execute("select * from annotation_labels order by id"): 
                obj=dict(row); obj['value']=json.loads(obj.pop('value_json')) if obj['value_json'] is not None else None; f.write(json.dumps(obj,ensure_ascii=False,separators=(',',':'))+'\n')
        return path,events_path

    def finish_attempt(self, attempt_id: int, score: int | None, duration: float, max_speed: float,
                       collisions: int, cause: str, params: dict, status: str = "complete",
                       green_orbs: int = 0, blue_orbs: int = 0, shields_used: int = 0, successful_passages: int = 0,
                       score_verified: bool = False, score_source: str | None = None,
                       result_image_path: str | None = None):
        self.db.execute("UPDATE attempts SET ended_at=?,score=?,duration_s=?,max_speed=?,collisions=?,cause=?,controller_json=?,status=?,green_orbs=?,blue_orbs=?,shields_used=?,successful_passages=?,score_verified=?,score_source=?,result_image_path=? WHERE id=?",
          (time.time(),score,duration,max_speed,collisions,cause,json.dumps(params),status,green_orbs,blue_orbs,shields_used,successful_passages,int(score_verified),score_source,result_image_path,attempt_id)); self.db.commit()

    def unverified_score_queue(self):
        """Return pending Ranked scores with retained result or nearby observation images."""
        self.flush_observations()
        rows=[dict(row) for row in self.db.execute("""
            SELECT id,started_at,ended_at,duration_s,score,score_source,cause,result_image_path
            FROM attempts a WHERE mode='ranked' AND status='complete' AND score_verified=0
              AND NOT EXISTS (SELECT 1 FROM events e WHERE e.attempt_id=a.id
                              AND e.kind='score_review_excluded_missing_screenshot')
            ORDER BY ended_at DESC,id DESC
        """)]
        fallback_ids=[]
        legacy_result_dir=self.path.resolve().parent/"results"
        for row in rows:
            path=Path(row["result_image_path"]) if row.get("result_image_path") else legacy_result_dir/f"attempt_{row['id']}_result.png"
            if path.exists():
                row["result_image_path"]=str(path.resolve())
                row["image_source"]="result"
            else:
                row["result_image_path"]=None
                row["image_source"]="missing"
                fallback_ids.append(int(row["id"]))

        # Older recordings did not persist the result-card path. Recover a
        # nearby captured observation image when one is available, but label it
        # clearly because it may show the last gameplay frame instead.
        if fallback_ids:
            placeholders=",".join("?" for _ in fallback_ids)
            endings={int(r["id"]):float(r["ended_at"] or r["started_at"]) for r in rows}
            best={}
            for attempt_id,ts,image_path,state in self.db.execute(
                    f"SELECT attempt_id,ts_capture,image_path,state FROM observations "
                    f"WHERE attempt_id IN ({placeholders}) AND image_path IS NOT NULL",
                    fallback_ids):
                attempt_id=int(attempt_id)
                path=Path(str(image_path))
                delta=abs(float(ts)-endings[attempt_id])
                if delta<=2.0 and path.exists() and (attempt_id not in best or delta<best[attempt_id][0]):
                    best[attempt_id]=(delta,path,str(state or "unknown"))
            for row in rows:
                recovered=best.get(int(row["id"]))
                if recovered:
                    _,path,state=recovered
                    row["result_image_path"]=str(path.resolve())
                    row["image_source"]=f"nearby observation ({state}; may not show result card)"
        return rows

    def exclude_missing_score_screenshots(self):
        """Permanently remove screenshotless pending entries from score review.

        Attempt history and unverified score values are retained. The audit
        event records why these rows no longer appear in the review queue.
        """
        missing=[row for row in self.unverified_score_queue() if row.get('image_source')=='missing']
        now=time.time()
        self.db.executemany("INSERT INTO events(attempt_id,timestamp,kind,detail) VALUES(?,?,?,?)",
                            [(int(row['id']),now,'score_review_excluded_missing_screenshot',
                              json.dumps({'reason':'no retained result screenshot or nearby observation image',
                                          'unverified_score':row.get('score')})) for row in missing])
        self.db.commit()
        return len(missing)

    def verify_score_manual(self,attempt_id:int,score:int):
        """Store a user-confirmed Ranked score and retain an audit event."""
        score=int(score)
        if score<0 or score>10_000_000:
            raise ValueError("Score must be between 0 and 10,000,000")
        row=self.db.execute("SELECT mode,status,score,score_verified FROM attempts WHERE id=?",(int(attempt_id),)).fetchone()
        if row is None:
            raise ValueError("Attempt no longer exists")
        if row["mode"]!="ranked" or row["status"]!="complete":
            raise ValueError("Only completed Ranked attempts can be reviewed")
        if row["score_verified"]:
            raise ValueError("This score has already been verified")
        previous=row["score"]
        self.db.execute("UPDATE attempts SET score=?,score_verified=1,score_source='manual_review' WHERE id=?",
                        (score,int(attempt_id)))
        self.db.execute("INSERT INTO events(attempt_id,timestamp,kind,detail) VALUES(?,?,?,?)",
                        (int(attempt_id),time.time(),"score_manual_review",
                         json.dumps({"entered_score":score,"previous_unverified_score":previous})))
        self.db.commit()
        return score

    def manually_verified_score_index(self):
        """Return manually confirmed Ranked score values and their source attempts."""
        rows=self.db.execute("""
            SELECT score,id FROM attempts
            WHERE mode='ranked' AND status='complete' AND score_verified=1
              AND score_source='manual_review' AND score IS NOT NULL
            ORDER BY id
        """).fetchall()
        result={}
        for row in rows:
            result.setdefault(int(row['score']),[]).append(int(row['id']))
        return result

    def manual_score_correction_count(self):
        """Count human-confirmed scores used as OCR training labels."""
        row=self.db.execute("""
            SELECT COUNT(*) FROM attempts WHERE mode='ranked' AND status='complete'
              AND score_verified=1 AND score_source='manual_review' AND score IS NOT NULL
        """).fetchone()
        return int(row[0])

    def verify_score_ocr_duplicate(self,attempt_id:int,score:int,matched_attempt_id:int,source:str,detail:str=''):
        """Verify a pending score only when it matches a human-confirmed score."""
        attempt_id=int(attempt_id); score=int(score); matched_attempt_id=int(matched_attempt_id)
        row=self.db.execute("SELECT mode,status,score_verified FROM attempts WHERE id=?",(attempt_id,)).fetchone()
        if row is None or row['mode']!='ranked' or row['status']!='complete' or row['score_verified']:
            return False
        reference=self.db.execute("""
            SELECT 1 FROM attempts WHERE id=? AND mode='ranked' AND status='complete'
              AND score_verified=1 AND score_source='manual_review' AND score=?
        """,(matched_attempt_id,score)).fetchone()
        if not reference:
            return False
        self.db.execute("UPDATE attempts SET score=?,score_verified=1,score_source='ocr_duplicate_match' WHERE id=?",
                        (score,attempt_id))
        self.db.execute("INSERT INTO events(attempt_id,timestamp,kind,detail) VALUES(?,?,?,?)",
                        (attempt_id,time.time(),'score_ocr_duplicate_match',json.dumps({
                            'score':score,'matched_manual_attempt_id':matched_attempt_id,
                            'ocr_source':source,'ocr_detail':detail[:500]
                        })))
        self.db.commit()
        return True

    def verify_score_ocr_consensus(self, attempt_id:int, score:int, evidence,
                                   source:str, detail:str=''):
        """Promote a result-card score only when two distinct OCR fields agree."""
        attempt_id=int(attempt_id); score=int(score)
        allowed={'score_label_ocr','exact_score_glyphs','manual_cnn','gain_ocr'}
        evidence=tuple(sorted(set(evidence or ()) & allowed))
        if score<0 or score>10_000_000 or len(evidence)<2:
            return False
        if any(digit in str(score) for digit in '14') and not ({'score_label_ocr','gain_ocr'} & set(evidence)):
            return False
        row=self.db.execute("SELECT mode,status,score_verified,result_image_path FROM attempts WHERE id=?",
                            (attempt_id,)).fetchone()
        if row is None or row['mode']!='ranked' or row['status']!='complete' or row['score_verified']:
            return False
        result_path=Path(row['result_image_path']) if row['result_image_path'] else self.path.resolve().parent/'results'/f'attempt_{attempt_id}_result.png'
        if not result_path.is_file():
            return False
        self.db.execute("UPDATE attempts SET score=?,score_verified=1,score_source='ocr_consensus_auto' WHERE id=?",
                        (score,attempt_id))
        self.db.execute("INSERT INTO events(attempt_id,timestamp,kind,detail) VALUES(?,?,?,?)",
                        (attempt_id,time.time(),'score_ocr_consensus_auto',json.dumps({
                            'score':score,'evidence':evidence,'ocr_source':source,
                            'ocr_detail':detail[:500]
                        })))
        self.db.commit()
        return True

    def record_ocr_scan_candidate(self,attempt_id:int,score:int,source:str,detail:str=''):
        """Store a non-verifying OCR suggestion for the manual review list."""
        attempt_id=int(attempt_id); score=int(score)
        row=self.db.execute("SELECT mode,status,score_verified,score FROM attempts WHERE id=?",(attempt_id,)).fetchone()
        if row is None or row['mode']!='ranked' or row['status']!='complete' or row['score_verified']:
            return False
        previous=row['score']
        self.db.execute("UPDATE attempts SET score=?,score_source='ocr_batch_candidate' WHERE id=?",(score,attempt_id))
        self.db.execute("INSERT INTO events(attempt_id,timestamp,kind,detail) VALUES(?,?,?,?)",
                        (attempt_id,time.time(),'score_ocr_batch_candidate',json.dumps({
                            'suggested_score':score,'previous_unverified_score':previous,
                            'ocr_source':source,'ocr_detail':detail[:500]
                        })))
        self.db.commit()
        return True

    def set_setting(self,key,value):
        self.db.execute("INSERT INTO settings(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",(key,json.dumps(value))); self.db.commit()

    def get_setting(self,key,default=None):
        row=self.db.execute("SELECT value FROM settings WHERE key=?",(key,)).fetchone()
        return json.loads(row[0]) if row else default

    @classmethod
    def stats_from_path_readonly(cls, path, mode="ranked", since_started_at=None, now=None):
        """Read a saved phone database without initializing or modifying it."""
        resolved = Path(path).resolve()
        uri = f"file:{resolved.as_posix()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=1.0)
        conn.row_factory = sqlite3.Row
        store = object.__new__(cls)
        store.path = resolved
        store.db = conn
        end = time.time() if now is None else float(now)
        try:
            result = store.stats(mode)
            result["last_24h"] = store.score_period_stats(end - 86400, end, mode)
            if since_started_at is not None:
                result["since_program_start"] = store.score_period_stats(
                    float(since_started_at), end, mode)
            return result
        finally:
            conn.close()

    @classmethod
    def score_window_stats_from_path_readonly(cls, path, hours, mode="ranked", now=None):
        """Read a custom score window from a saved phone database, read-only."""
        try:
            hours = int(hours)
        except (TypeError, ValueError) as exc:
            raise ValueError("Hours must be a whole number from 1 to 720") from exc
        if hours < 1 or hours > 720:
            raise ValueError("Hours must be between 1 and 720")
        end = time.time() if now is None else float(now)
        resolved = Path(path).resolve()
        conn = sqlite3.connect(f"file:{resolved.as_posix()}?mode=ro", uri=True, timeout=1.0)
        conn.row_factory = sqlite3.Row
        store = object.__new__(cls)
        store.path = resolved
        store.db = conn
        try:
            result = store.score_period_stats(end - hours * 3600, end, mode)
            result["hours"] = hours
            return result
        finally:
            conn.close()

    @classmethod
    def score_window_stats_from_paths_readonly(cls, paths, hours, mode="ranked", now=None):
        """Aggregate a score window across distinct phone databases."""
        unique = {}
        for path in paths:
            resolved = Path(path).resolve()
            unique.setdefault(str(resolved).casefold(), resolved)
        end = time.time() if now is None else float(now)
        results = [cls.score_window_stats_from_path_readonly(path, hours, mode, end)
                   for path in unique.values() if path.is_file()]
        start = end - int(hours) * 3600
        return {
            "mode": mode, "hours": int(hours), "window_start": start, "window_end": end,
            "phone_databases": len(results),
            "completed_attempts": sum(r["completed_attempts"] for r in results),
            "verified_points": sum(r["verified_points"] for r in results),
            "verified_attempts": sum(r["verified_attempts"] for r in results),
            "unverified_attempts": sum(r["unverified_attempts"] for r in results),
        }

    @classmethod
    def unverified_score_queue_from_path_readonly(cls, path):
        """Return screenshot-backed pending scores from a disconnected phone DB."""
        resolved = Path(path).resolve()
        conn = sqlite3.connect(f"file:{resolved.as_posix()}?mode=ro", uri=True, timeout=1.0)
        conn.row_factory = sqlite3.Row
        try:
            rows = [dict(row) for row in conn.execute("""
                SELECT id,started_at,ended_at,duration_s,score,score_source,cause,result_image_path
                FROM attempts a WHERE mode='ranked' AND status='complete' AND score_verified=0
                  AND NOT EXISTS (SELECT 1 FROM events e WHERE e.attempt_id=a.id
                                  AND e.kind='score_review_excluded_missing_screenshot')
                ORDER BY ended_at DESC,id DESC
            """)]
            fallback_ids = []
            legacy_result_dir = resolved.parent / "results"
            for row in rows:
                image = Path(row["result_image_path"]) if row.get("result_image_path") else legacy_result_dir / f"attempt_{row['id']}_result.png"
                if not image.is_absolute():
                    image = resolved.parent / image
                if image.is_file():
                    row["result_image_path"] = str(image.resolve())
                    row["image_source"] = "result"
                else:
                    row["result_image_path"] = None
                    row["image_source"] = "missing"
                    fallback_ids.append(int(row["id"]))
            if fallback_ids:
                placeholders = ",".join("?" for _ in fallback_ids)
                endings = {int(r["id"]): float(r["ended_at"] or r["started_at"]) for r in rows}
                best = {}
                for aid, ts, image_path, state in conn.execute(
                        f"SELECT attempt_id,ts_capture,image_path,state FROM observations "
                        f"WHERE attempt_id IN ({placeholders}) AND image_path IS NOT NULL", fallback_ids):
                    aid = int(aid)
                    image = Path(str(image_path))
                    if not image.is_absolute():
                        image = resolved.parent / image
                    delta = abs(float(ts) - endings[aid])
                    if delta <= 2.0 and image.is_file() and (aid not in best or delta < best[aid][0]):
                        best[aid] = (delta, image, str(state or "unknown"))
                for row in rows:
                    recovered = best.get(int(row["id"]))
                    if recovered:
                        _, image, state = recovered
                        row["result_image_path"] = str(image.resolve())
                        row["image_source"] = f"nearby observation ({state}; may not show result card)"
            return [row for row in rows if row.get("result_image_path")]
        finally:
            conn.close()

    @classmethod
    def manually_verified_score_index_from_path_readonly(cls, path):
        """Read human-confirmed scores for a phone without opening its device."""
        resolved = Path(path).resolve()
        conn = sqlite3.connect(f"file:{resolved.as_posix()}?mode=ro", uri=True, timeout=1.0)
        try:
            result = {}
            for score, attempt_id in conn.execute("""
                SELECT score,id FROM attempts
                WHERE mode='ranked' AND status='complete' AND score_verified=1
                  AND score_source='manual_review' AND score IS NOT NULL ORDER BY id
            """):
                result.setdefault(int(score), []).append(int(attempt_id))
            return result
        finally:
            conn.close()

    @classmethod
    def manual_score_correction_count_from_path_readonly(cls, path):
        resolved = Path(path).resolve()
        conn = sqlite3.connect(f"file:{resolved.as_posix()}?mode=ro", uri=True, timeout=1.0)
        try:
            row = conn.execute("""
                SELECT COUNT(*) FROM attempts WHERE mode='ranked' AND status='complete'
                  AND score_verified=1 AND score_source='manual_review' AND score IS NOT NULL
            """).fetchone()
            return int(row[0])
        finally:
            conn.close()

    def stats(self, mode: str = "ranked") -> dict:
        r=self.db.execute("SELECT COUNT(*) attempts,COALESCE(MAX(CASE WHEN score_verified=1 THEN score END),0) best,COALESCE(AVG(CASE WHEN score_verified=1 THEN score END),0) avg,COALESCE(SUM(CASE WHEN score_verified=1 THEN score ELSE 0 END),0) total_score,COALESCE(SUM(CASE WHEN score IS NOT NULL AND score_verified=0 THEN score ELSE 0 END),0) unverified_score_total,COALESCE(SUM(CASE WHEN score IS NOT NULL AND score_verified=0 THEN 1 ELSE 0 END),0) unverified_score_count,COALESCE(SUM(CASE WHEN score IS NULL THEN 1 ELSE 0 END),0) missing_score_count,COALESCE(MAX(duration_s),0) best_duration,COALESCE(SUM(green_orbs),0) green,COALESCE(SUM(blue_orbs),0) blue,COALESCE(SUM(collisions),0) collisions,COALESCE(SUM(successful_passages),0) passages FROM attempts WHERE status='complete' AND mode=?",(mode,)).fetchone()
        last=self.db.execute("SELECT score,duration_s FROM attempts WHERE status='complete' AND mode=? AND score_verified=1 ORDER BY id DESC LIMIT 1",(mode,)).fetchone()
        reviewable=self.db.execute("""
            SELECT COUNT(*) FROM attempts a WHERE a.status='complete' AND a.mode=? AND a.score_verified=0
              AND NOT EXISTS (SELECT 1 FROM events e WHERE e.attempt_id=a.id
                              AND e.kind='score_review_excluded_missing_screenshot')
        """,(mode,)).fetchone()[0]
        excluded=self.db.execute("""
            SELECT COUNT(DISTINCT a.id) FROM attempts a JOIN events e ON e.attempt_id=a.id
            WHERE a.status='complete' AND a.mode=? AND a.score_verified=0
              AND e.kind='score_review_excluded_missing_screenshot'
        """,(mode,)).fetchone()[0]
        now=time.time(); since=float(self.get_setting("program_started_at",now))
        def period(start):
            x=self.db.execute("SELECT COALESCE(SUM(CASE WHEN score_verified=1 THEN score ELSE 0 END),0) score,COALESCE(SUM(CASE WHEN score_verified=1 THEN 1 ELSE 0 END),0) n,COALESCE(SUM(CASE WHEN score IS NULL OR score_verified=0 THEN 1 ELSE 0 END),0) missing FROM attempts WHERE status='complete' AND mode=? AND ended_at>=? AND ended_at<=?",(mode,start,now)).fetchone()
            return {"score":int(x["score"]),"attempts":int(x["n"]),"missing_scores":int(x["missing"])}
        return {"mode":mode,"attempts":r["attempts"],"best_score":r["best"],"total_score":r["total_score"],"last_24h":period(now-86400),"since_program_start":period(since),"program_started_at":since,"unverified_score_total":r["unverified_score_total"],"unverified_score_count":r["unverified_score_count"],"missing_score_count":r["missing_score_count"],"reviewable_score_count":int(reviewable),"excluded_missing_screenshot_count":int(excluded),"average_score":round(r["avg"],2),"best_duration":round(r["best_duration"],1),"last_score":last["score"] if last else None,"green_orbs":r["green"],"blue_orbs":r["blue"],"collisions":r["collisions"],"passages":r["passages"]}

    def score_window_stats(self, hours: int, mode: str = "ranked", now: float | None = None) -> dict:
        """Sum verified scores from completed attempts ending in the last N hours."""
        try:
            hours = int(hours)
        except (TypeError, ValueError) as exc:
            raise ValueError("Hours must be a whole number from 1 to 720") from exc
        if hours < 1 or hours > 720:
            raise ValueError("Hours must be between 1 and 720")
        if mode not in ("ranked", "practice"):
            raise ValueError(f"Unsupported game mode: {mode}")

        end = time.time() if now is None else float(now)
        start = end - hours * 3600
        result = self.score_period_stats(start, end, mode)
        result["hours"] = hours
        return result

    def score_period_stats(self, start: float, end: float, mode: str = "ranked") -> dict:
        """Summarize verified scores for completed attempts within a timestamp range."""
        start = float(start)
        end = float(end)
        if end < start:
            raise ValueError("Period end must be at or after its start")
        if mode not in ("ranked", "practice"):
            raise ValueError(f"Unsupported game mode: {mode}")
        row = self.db.execute("""
            SELECT COUNT(*) AS completed_attempts,
                   COALESCE(SUM(CASE WHEN score_verified=1 THEN score ELSE 0 END),0) AS verified_points,
                   COALESCE(SUM(CASE WHEN score_verified=1 THEN 1 ELSE 0 END),0) AS verified_attempts,
                   COALESCE(SUM(CASE WHEN score IS NULL OR score_verified=0 THEN 1 ELSE 0 END),0) AS unverified_attempts
            FROM attempts
            WHERE status='complete' AND mode=? AND ended_at>=? AND ended_at<=?
        """, (mode, start, end)).fetchone()
        return {
            "mode": mode,
            "window_start": start,
            "window_end": end,
            "completed_attempts": int(row["completed_attempts"]),
            "verified_points": int(row["verified_points"]),
            "verified_attempts": int(row["verified_attempts"]),
            "unverified_attempts": int(row["unverified_attempts"]),
        }

    def close(self):
        self.db.commit(); self.db.close()
