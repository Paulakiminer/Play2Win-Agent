"""Conservative nearest-route memory from recent ranked real-device runs."""
from __future__ import annotations

import json
import math
import time


FEATURES=("player_y_norm","velocity_norm","gap_center","gap_width","obstacle_distance_norm")
SCALES={"player_y_norm":.065,"velocity_norm":.28,"gap_center":.065,"gap_width":.055,"obstacle_distance_norm":.14}


class TrajectoryMemory:
    """Reuse a clear action consensus only when the same gate index/geometry matches.

    Completed ranked episodes with a verified score or detected passages enter
    the memory. Unverified OCR scores are never read as quality labels; these
    episodes use detected passage counts only and have capped influence. Tap
    labels additionally require an ADB-completed input; skipped or failed taps
    are excluded. Weak outcomes reduce a route's influence but are not flipped
    into false action labels because failure attribution is not known.
    The memory is intentionally a small tie-breaker around the predictive
    controller, not a replacement policy or an asserted RL model.
    """

    def __init__(self,store,hours:int=24):
        self.store=store
        self.hours=max(1,int(hours))
        self.examples=[]
        self._examples_by_gate={}
        self.attempt_count=0
        self.last_refresh=0.0
        self.refresh()

    def refresh(self)->dict:
        rows=self.store.trajectory_examples(self.hours)
        parsed=[]
        scores=[]
        passages=[]
        for row in rows:
            try: context=json.loads(row["context_json"])
            except (TypeError,json.JSONDecodeError): continue
            if any(context.get(k) is None for k in FEATURES) or context.get("gate_index") is None:
                continue
            parsed.append((row,context))
            if bool(row.get("score_verified")):
                scores.append(max(0,int(row.get("score") or 0)))
            passages.append(max(0,int(row.get("successful_passages") or 0)))
        max_score=max(scores,default=0)
        max_pass=max(passages,default=0)
        memory=[]
        for row,ctx in parsed:
            score_verified=bool(row.get("score_verified"))
            score=max(0,int(row.get("score") or 0)) if score_verified else 0
            gates=max(0,int(row.get("successful_passages") or 0))
            score_quality=math.log1p(score)/math.log1p(max_score) if max_score else 0.0
            pass_quality=gates/max_pass if max_pass else 0.0
            # Passage-only evidence is useful for alignment, but cannot be
            # treated as equivalent to a verified final score.
            quality=(.65*score_quality+.35*pass_quality) if score_verified else min(.60,.60*pass_quality)
            memory.append({"action":row["action"],"context":ctx,"attempt_id":int(row["attempt_id"]),
                           "quality":max(0.0,min(1.0,quality)),"score":score,
                           "score_verified":score_verified,"passages":gates})
        self.examples=memory
        # The real-time controller asks for advice at frame rate. Most stored
        # examples belong to unrelated gate numbers, so index once at refresh
        # rather than scanning and re-filtering the entire history each frame.
        # Lists preserve the original database order, keeping tie-breaking and
        # recommendations identical to the previous implementation.
        by_gate={}
        for sample in memory:
            gate=int(sample["context"].get("gate_index",-1))
            by_gate.setdefault(gate,[]).append(sample)
        self._examples_by_gate=by_gate
        self.attempt_count=len({r["attempt_id"] for r in memory})
        self.last_refresh=time.time()
        return {"examples":len(memory),"attempts":self.attempt_count,"hours":self.hours,
                "score_verified_attempts":len({int(r["attempt_id"]) for r,c in parsed if bool(r.get("score_verified"))})}

    @staticmethod
    def features(scene,physics,width:int,height:int,gate_index:int)->dict:
        gap=scene.gap
        if not gap or scene.next_obstacle_x is None:
            return {}
        px=scene.player[0] if scene.player else width*.249
        py=scene.player[1] if scene.player else physics.state.position
        if py is None:
            return {}
        return {"player_y_norm":float(py)/max(1,height),
                "velocity_norm":float(physics.state.velocity)/max(1,height),
                "gap_center":(float(gap[0])+float(gap[1]))/2,
                "gap_width":float(gap[1])-float(gap[0]),
                "obstacle_distance_norm":(float(scene.next_obstacle_x)-float(px))/max(1,width),
                "gate_index":int(gate_index)}

    def recommend(self,features:dict,min_examples:int=7,min_attempts:int=3)->dict|None:
        if len(self.examples)<min_examples or not features:
            return None
        neighbors=[]
        gate=int(features.get("gate_index",-1))
        for sample in self._examples_by_gate.get(gate,()):
            ctx=sample["context"]
            dist2=0.0
            for key in FEATURES:
                value=ctx.get(key)
                target=features.get(key)
                if value is None or target is None:
                    dist2+=9.0
                else:
                    dist2+=((float(value)-float(target))/SCALES[key])**2
            distance=math.sqrt(dist2)
            if distance<=3.25:
                neighbors.append((distance,sample))
        neighbors.sort(key=lambda x:x[0])
        neighbors=neighbors[:11]
        attempts={sample["attempt_id"] for _,sample in neighbors}
        if len(neighbors)<min_examples or len(attempts)<min_attempts:
            return None
        votes={"tap":0.0,"wait":0.0}
        for distance,sample in neighbors:
            # Weight evidence by outcome; low quality is downweighted rather
            # than relabeled as the opposite action without causal evidence.
            weight=(.05+.95*sample["quality"])/(1.0+distance*distance)
            votes[sample["action"]]+=weight
        total=votes["tap"]+votes["wait"]
        if total<=0:
            return None
        action=max(votes,key=votes.get)
        confidence=votes[action]/total
        if confidence<.90:
            return None
        return {"action":action,"confidence":confidence,"examples":len(neighbors),
                "attempts":len(attempts),"tap_weight":votes["tap"],"wait_weight":votes["wait"]}
