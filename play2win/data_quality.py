"""Read-only audit and transition export for the existing SQLite experience."""
from __future__ import annotations
import argparse, json, sqlite3
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
DB=ROOT/'data'/'play2win.sqlite3'

def build_report(db_path=DB):
    c=sqlite3.connect(f'file:{Path(db_path).resolve().as_posix()}?mode=ro',uri=True); c.row_factory=sqlite3.Row
    tables={r['name']:[x['name'] for x in c.execute(f"pragma table_info('{r['name']}')")] for r in c.execute("select name from sqlite_master where type='table' and name not like 'sqlite_%'")}
    report={'database':str(db_path),'tables':tables,'counts':{},'attempts_by_mode_status':[],'frame_states':[],'actions':[],'events':[],'coverage':{},'transition_reconstruction':{},'suitability':{},'labeling':{}}
    for t in tables: report['counts'][t]=c.execute(f'select count(*) from "{t}"').fetchone()[0]
    report['attempts_by_mode_status']=[dict(r) for r in c.execute('select mode,status,count(*) count,min(id) first_id,max(id) last_id from attempts group by mode,status order by mode,status')]
    report['frame_states']=[dict(r) for r in c.execute('select state,count(*) count from frames group by state order by count desc')]
    report['actions']=[dict(r) for r in c.execute('select action,count(*) count from frames group by action')]
    report['events']=[dict(r) for r in c.execute('select kind,count(*) count from events group by kind order by count desc')]
    n=report['counts'].get('frames',0)
    for col in tables['frames']:
        if col not in ('id','attempt_id','timestamp'): report['coverage'][col]=c.execute(f'select count("{col}") from frames').fetchone()[0]
    report['transition_reconstruction']={'adjacent_pairs_within_attempt':c.execute('select count(*) from (select id,attempt_id,timestamp,lead(attempt_id) over(order by attempt_id,timestamp) next_attempt,lead(timestamp) over(order by attempt_id,timestamp) next_ts from frames) where attempt_id=next_attempt and next_ts>timestamp').fetchone()[0], 'max_gap_s':c.execute('select max(dt) from (select timestamp-lag(timestamp) over(partition by attempt_id order by timestamp) dt from frames)').fetchone()[0], 'warning':'Actions are sampled at ~120ms and represent controller decisions; no screenshot pixels, action completion timestamps, or exact frame-level causal labels are stored.'}
    report['suitability']={'DQN_offline': 'transition replay possible after filtering PLAYING rows and attaching event-derived rewards; off-policy extrapolation risk is high and behavior support must be constrained.', 'PPO': 'not directly trainable from a fixed logged dataset; PPO requires policy-generated on-policy rollouts. Existing records are useful for simulator calibration, evaluation, and behavior-cloning initialization.', 'Recurrent_PPO': 'attempts provide ordered partial-observation sequences suitable for sequence analysis/pretraining, but true recurrent PPO updates require new on-policy rollouts.', 'supervised_learning':'actions can be labels for controller imitation; they are not human labels and should not be treated as optimal actions.', 'perception':'no screenshots are stored per frame; result screenshots only support score OCR, so these rows cannot train visual detectors.'}
    report['labeling']={'obstacle_passage_events':report['events'],'death':'attempts with status complete and cause game_over provide terminal death labels; game_over frames also exist but are sparse.', 'collision':'shield_used events are collision proxies when shields drop; deaths with zero shields are inferred from terminal cause, not a dedicated collision sensor.', 'orbs':'green_orb_collected and blue_orb_progress events exist; counts on attempt rows aggregate them.', 'quality':'event-derived rewards are delayed and can be aligned to intervals, but values should retain a source/confidence flag.'}
    report['example_attempts']=[dict(r) for r in c.execute('select a.id,a.mode,a.status,a.score,a.score_verified,a.duration_s,a.collisions,a.successful_passages,a.green_orbs,a.blue_orbs,a.shields_used,a.cause,count(f.id) frame_count from attempts a left join frames f on f.attempt_id=a.id group by a.id order by a.id limit 8')]
    report['example_frames']=[dict(r) for r in c.execute('select * from frames order by id limit 5')]
    report['example_events']=[dict(r) for r in c.execute('select * from events order by id limit 10')]
    c.close(); return report

def export_transitions(db_path=DB,out_path=None):
    c=sqlite3.connect(f'file:{Path(db_path).resolve().as_posix()}?mode=ro',uri=True); c.row_factory=sqlite3.Row
    rows=c.execute('select f.*,a.status attempt_status,a.mode,a.score,a.score_verified,a.collisions,a.successful_passages,a.cause from frames f join attempts a on a.id=f.attempt_id where a.status in (\'complete\',\'calibration\') order by f.attempt_id,f.timestamp').fetchall()
    events=c.execute('select attempt_id,timestamp,kind,detail from events where attempt_id is not null order by timestamp').fetchall(); c.close()
    by={}
    for e in events: by.setdefault(e['attempt_id'],[]).append(e)
    out=[]; last_playing={}
    for r in rows:
        if r['state']=='playing': last_playing[r['attempt_id']]=r['id']
    for i,r in enumerate(rows[:-1]):
        n=rows[i+1]
        if r['attempt_id']!=n['attempt_id'] or r['state']!='playing': continue
        if r['player_y'] is None or n['player_y'] is None: continue
        ev=[dict(e) for e in by.get(r['attempt_id'],[]) if r['timestamp']<e['timestamp']<=n['timestamp']]
        reward=0.0; labels=[]
        for e in ev:
            k=e['kind']; labels.append(k)
            if k=='obstacle_passed': reward+=1.0
            elif k=='green_orb_collected': reward+=.25
            elif k=='blue_orb_progress': reward+=.15
            elif k=='shield_used': reward-=.35
        terminal=(r['attempt_id'] in last_playing and r['id']==last_playing[r['attempt_id']] and r['attempt_status']=='complete' and r['cause']=='game_over')
        if n['state']=='game_over' or terminal: reward-=1.0; labels.append('terminal_death_inferred')
        obs=[r[k] for k in ('player_y','velocity','acceleration','obstacle_x','gap_top','gap_bottom','shields','risk')]
        nxt=[n[k] for k in ('player_y','velocity','acceleration','obstacle_x','gap_top','gap_bottom','shields','risk')]
        if any(v is None for v in obs+nxt): continue
        out.append({'attempt_id':r['attempt_id'],'frame_id':r['id'],'next_frame_id':n['id'],'dt_s':n['timestamp']-r['timestamp'],'observation':obs,'action':1 if r['action']=='tap' else 0,'next_observation':nxt,'reward':reward,'reward_labels':labels,'reward_confidence':'event' if labels else 'survival_only','terminal':n['state']=='game_over','mode':r['mode']})
    dest=Path(out_path or ROOT/'data'/'rl_transitions.jsonl'); dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.open('w',encoding='utf-8') as f:
        for x in out: f.write(json.dumps(x,separators=(',',':'))+'\n')
    return dest,len(out)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--db',default=str(DB)); p.add_argument('--out',default=str(ROOT/'data'/'data_quality_report.json')); p.add_argument('--export-transitions',action='store_true'); a=p.parse_args()
    report=build_report(a.db); Path(a.out).write_text(json.dumps(report,indent=2,default=str),encoding='utf-8'); print(json.dumps(report,indent=2,default=str))
    if a.export_transitions: print('transition export:',export_transitions(a.db))
if __name__=='__main__': main()
