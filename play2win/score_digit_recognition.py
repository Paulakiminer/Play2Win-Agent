"""Independent score digit CNN and verified screenshot dataset utilities."""
from __future__ import annotations
import argparse,csv,json,random,sqlite3,time,hashlib
from pathlib import Path
import cv2,numpy as np
ROOT=Path(__file__).resolve().parents[1]; DATA=ROOT/'data'/'score_ocr'; MODEL=ROOT/'checkpoints'/'ocr'

def _digit_net():
    import torch
    from torch import nn
    class Net(nn.Module):
        def __init__(self):
            super().__init__(); self.net=nn.Sequential(nn.Conv2d(1,16,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(16,32,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.Flatten(),nn.Linear(32*9*7,64),nn.ReLU(),nn.Linear(64,10))
        def forward(self,x): return self.net(x)
    return Net()

def collect_manual_corrections(db_path=None,db_paths=None):
    """Build a digit manifest from human-corrected scores on all phone DBs."""
    out_dir=DATA/'manual_corrections'; out_dir.mkdir(parents=True,exist_ok=True)
    if db_paths is None:
        if db_path is not None:
            db_paths=[db_path]
        else:
            db_paths=[ROOT/'data'/'play2win.sqlite3']
            mapping=ROOT/'data'/'device_databases.json'
            try:
                for relative in json.loads(mapping.read_text(encoding='utf-8')).values():
                    db_paths.append(ROOT/relative)
            except (OSError,ValueError,TypeError):
                pass
    elif isinstance(db_paths,(str,Path)):
        db_paths=[db_paths]
    unique={}
    for candidate in db_paths:
        resolved=Path(candidate).resolve()
        unique.setdefault(str(resolved).casefold(),resolved)
    entries=[]; used=[]; skipped=[]; manual_count=0
    for resolved in unique.values():
        if not resolved.is_file():
            continue
        db_key=hashlib.sha1(str(resolved).casefold().encode('utf-8')).hexdigest()[:10]
        try:
            c=sqlite3.connect(f'file:{resolved.as_posix()}?mode=ro',uri=True); c.row_factory=sqlite3.Row
            rows=c.execute("SELECT id,score,result_image_path FROM attempts WHERE status='complete' AND mode='ranked' AND score_verified=1 AND score_source='manual_review' AND score IS NOT NULL ORDER BY id").fetchall(); c.close()
        except sqlite3.Error as exc:
            skipped.append({'database':str(resolved),'reason':f'database read error: {exc}'}); continue
        manual_count+=len(rows)
        results=resolved.parent/'results'
        for row in rows:
            aid=int(row['id']); text=str(int(row['score'])); attempt_key=f'{db_key}:{aid}'
            path=Path(row['result_image_path']) if row['result_image_path'] else results/f'attempt_{aid}_result.png'
            if not path.is_absolute():
                path=ROOT/path
            if not path.exists():
                skipped.append({'database':str(resolved),'attempt_id':aid,'reason':'result screenshot missing'}); continue
            frame=cv2.imread(str(path))
            if frame is None:
                skipped.append({'database':str(resolved),'attempt_id':aid,'reason':'result screenshot unreadable'}); continue
            glyphs=segment_score(frame)
            if len(glyphs)!=len(text):
                skipped.append({'database':str(resolved),'attempt_id':aid,'reason':f'digit segmentation count {len(glyphs)} != corrected score length {len(text)}'}); continue
            used.append(attempt_key)
            for idx,(glyph,label) in enumerate(zip(glyphs,text)):
                gp=out_dir/f'{db_key}_attempt_{aid}_{idx}_{label}.png'
                if not cv2.imwrite(str(gp),glyph):
                    skipped.append({'database':str(resolved),'attempt_id':aid,'reason':f'could not write digit crop {idx}'}); continue
                entries.append([db_key,aid,idx,label,str(gp.resolve()),'manual_review'])
    manifest=out_dir/'labels.csv'
    with manifest.open('w',newline='',encoding='utf-8') as f:
        wr=csv.writer(f); wr.writerow(['database_key','attempt_id','digit_index','label','image_path','source']); wr.writerows(entries)
    report={'source':'all configured phone databases; SQLite attempts with score_source=manual_review',
            'manual_scores_found':manual_count,
            'attempts_used':len(set(used)),'digit_samples':len(entries),'skipped_attempts':skipped,
            'manifest':str(manifest.resolve())}
    (out_dir/'collection_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    return report

def train_manual_corrections(epochs=30,seed=31,db_paths=None):
    """Train/evaluate a grouped holdout model from manual corrections.

    Attempt IDs are split as groups to prevent digits from one screenshot
    appearing in both train and validation. Saves a versioned candidate and
    only updates the active pointer when the full-score holdout is usable.
    """
    import torch
    from torch import nn
    from torch.utils.data import DataLoader,TensorDataset
    collection=collect_manual_corrections(db_paths=db_paths); manifest=Path(collection['manifest'])
    rows=list(csv.DictReader(manifest.open(encoding='utf-8')))
    if len(rows)<100 or collection['attempts_used']<20:
        raise RuntimeError(f"Need >=20 corrected screenshots and >=100 digit crops; found {collection['attempts_used']} screenshots, {len(rows)} digits")
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    data=[]; labels=[]; groups=[]; order=[]; invalid=[]
    for row in rows:
        im=cv2.imread(row['image_path'],cv2.IMREAD_GRAYSCALE)
        if im is None or im.shape!=(36,28):
            invalid.append(row['image_path']); continue
        data.append(im.astype(np.float32)[None]/255.); labels.append(int(row['label']))
        aid=int(row['attempt_id']); db_key=row.get('database_key','')
        group_key=f"{db_key}:{aid}"
        groups.append(group_key); order.append((group_key,db_key,aid,int(row['digit_index'])))
    if len(data)<100: raise RuntimeError(f'Only {len(data)} readable digit crops remain after loading')
    X=torch.tensor(np.asarray(data)); y=torch.tensor(labels,dtype=torch.long); groups=np.asarray(groups)
    aids=sorted(set(groups.tolist())); random.Random(seed).shuffle(aids)
    cut=max(1,min(len(aids)-1,int(len(aids)*.8))); train_ids=set(aids[:cut])
    tr=torch.tensor(np.isin(groups,list(train_ids))); va=~tr
    model=_digit_net(); opt=torch.optim.Adam(model.parameters(),lr=1e-3); lossf=nn.CrossEntropyLoss()
    loader=DataLoader(TensorDataset(X[tr],y[tr]),batch_size=32,shuffle=True)
    for _ in range(max(1,int(epochs))):
        model.train()
        for xb,yb in loader:
            opt.zero_grad(); lossf(model(xb),yb).backward(); opt.step()
    model.eval()
    with torch.no_grad(): pred=model(X[va]).argmax(1).numpy()
    yv=y[va].numpy(); digit_accuracy=float((pred==yv).mean()) if len(yv) else None
    heldout=[]
    for position,(group_key,db_key,aid,digit_index) in enumerate([order[i] for i in np.flatnonzero(va.numpy())]):
        heldout.append((group_key,db_key,aid,digit_index,int(yv[position]),int(pred[position])))
    grouped={}
    for group_key,db_key,aid,idx,truth,guess in heldout:
        grouped.setdefault(group_key,{'database_key':db_key,'attempt_id':aid,'digits':[]})['digits'].append((idx,truth,guess))
    mismatches=[]; correct=0
    for group_key,record in sorted(grouped.items()):
        items=record['digits']; items.sort(); truth=''.join(str(x[1]) for x in items); guess=''.join(str(x[2]) for x in items)
        if truth==guess: correct+=1
        else: mismatches.append({'database_key':record['database_key'],'attempt_id':record['attempt_id'],'truth':truth,'predicted':guess})
    full_accuracy=correct/len(grouped) if grouped else None
    MODEL.mkdir(parents=True,exist_ok=True)
    stamp=time.strftime('%Y%m%d_%H%M%S'); checkpoint=MODEL/f'score_cnn_manual_{stamp}.pt'
    torch.save({'state_dict':model.state_dict(),'digit_accuracy':digit_accuracy,
                'full_score_accuracy':full_accuracy,'train_samples':int(tr.sum()),
                'test_samples':int(va.sum()),'train_attempts':len(train_ids),
                'test_attempts':sorted(grouped),'label_source':'manual_review',
                'manual_scores_found':int(collection['manual_scores_found']),
                'attempts_used':int(collection['attempts_used']),
                'epochs':int(epochs),'seed':seed},checkpoint)
    promoted=False
    if full_accuracy is not None and len(grouped)>=5 and full_accuracy>=0.80:
        pointer=MODEL/'active_manual_review.json'
        pointer_tmp=pointer.with_suffix('.json.tmp')
        pointer_tmp.write_text(json.dumps({'checkpoint':checkpoint.relative_to(ROOT).as_posix(),'full_score_accuracy':full_accuracy,
                                          'digit_accuracy':digit_accuracy,'test_attempts':len(grouped),
                                          'manual_scores_found':int(collection['manual_scores_found']),
                                          'attempts_used':int(collection['attempts_used']),
                                          'label_source':'manual_review'},indent=2),encoding='utf-8')
        pointer_tmp.replace(pointer)
        promoted=True
    report={'label_source':'manual_review','manual_scores_found':collection['manual_scores_found'],
            'attempts_used':collection['attempts_used'],'digit_samples':len(data),
            'skipped_attempts':collection['skipped_attempts'],'invalid_crops':invalid,
            'train_attempts':len(train_ids),'test_attempts':len(grouped),
            'train_samples':int(tr.sum()),'test_samples':int(va.sum()),
            'epochs':int(epochs),'digit_accuracy':digit_accuracy,'full_score_accuracy':full_accuracy,
            'full_score_correct':correct,'full_score_mismatches':mismatches,
            'checkpoint':str(checkpoint.resolve()),'promoted_for_inference':promoted}
    report_path=ROOT/'data'/'reports'/'manual_score_ocr_training.json'; report_path.parent.mkdir(parents=True,exist_ok=True)
    report_path.write_text(json.dumps(report,indent=2),encoding='utf-8'); report['report']=str(report_path.resolve())
    return report

def predict_manual_model(frame):
    """Return a whole-score candidate and its weakest digit confidence, if active."""
    import torch
    pointer=MODEL/'active_manual_review.json'
    if not pointer.exists(): return None
    try:
        global _MANUAL_MODEL_CACHE
        meta=json.loads(pointer.read_text(encoding='utf-8')); checkpoint=Path(meta['checkpoint'])
        if not checkpoint.is_absolute():
            checkpoint=ROOT/checkpoint
        cache_key=(str(checkpoint),checkpoint.stat().st_mtime_ns)
        if globals().get('_MANUAL_MODEL_CACHE_KEY')!=cache_key:
            if not checkpoint.exists(): return None
            model=_digit_net(); payload=torch.load(checkpoint,map_location='cpu',weights_only=False)
            model.load_state_dict(payload['state_dict']); model.eval()
            _MANUAL_MODEL_CACHE=model; globals()['_MANUAL_MODEL_CACHE_KEY']=cache_key
        model=_MANUAL_MODEL_CACHE
        glyphs=segment_score(frame)
        if not glyphs: return None
        X=torch.tensor(np.asarray([g.astype(np.float32)[None]/255. for g in glyphs]))
        with torch.no_grad(): probs=torch.softmax(model(X),dim=1); conf,labels=probs.max(1)
        score=''.join(str(int(v)) for v in labels.tolist())
        return int(score),float(conf.min()),float(conf.mean())
    except Exception:
        return None

def scan_pending_screenshots(items,score_reader,manual_scores,progress=None):
    """OCR every retained pending screenshot and classify safe duplicate matches.

    ``manual_scores`` maps a human-confirmed score to one or more attempt IDs.
    A duplicate is eligible for automatic verification only from a retained
    result-card screenshot and a non-ambiguous ScoreReader result. Nearby
    observation frames can still produce suggestions, but stay manual-review
    only because they may not show the final score card.
    """
    results=[]; total=len(items)
    for index,item in enumerate(items,1):
        aid=int(item['id']); path=item.get('result_image_path'); image_source=str(item.get('image_source','missing'))
        database_key=item.get('_database_key')
        row={'attempt_id':aid,'path':path,'image_source':image_source,'score':None,
             'database_key':database_key,
             'source':None,'detail':'','status':'no_screenshot'}
        if path:
            try:
                frame=cv2.imread(str(path))
                if frame is None:
                    row['status']='image_error'; row['detail']='Screenshot could not be decoded.'
                else:
                    score,source,detail=score_reader.read_ranked_candidate(frame)
                    evidence=score_reader.verification_evidence(source,score) if score is not None else ()
                    row.update(score=score,source=source,detail=detail,evidence=list(evidence))
                    if score is None:
                        row['status']='unreadable'
                    elif image_source=='result' and evidence:
                        row['status']='consensus_match'
                    else:
                        score_index = manual_scores.get(database_key, manual_scores) if database_key else manual_scores
                        if score in score_index and image_source=='result':
                            row['status']='duplicate_match'
                            row['matched_attempt_id']=int(score_index[score][0])
                        elif score in score_index:
                            row['status']='matching_value_nonresult_image'
                        else:
                            row['status']='candidate_needs_review'
            except Exception as exc:
                row['status']='ocr_error'; row['detail']=str(exc)[:500]
        results.append(row)
        if progress and (index==total or index%10==0):
            progress(index,total)
    return results

def segment_score(frame):
    h,w=frame.shape[:2]; gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    roi=gray[int(h*.20):int(h*.32),int(w*.15):int(w*.85)]
    _,binary=cv2.threshold(roi,110,255,cv2.THRESH_BINARY)
    n,_,stats,_=cv2.connectedComponentsWithStats(binary)
    boxes=[]
    for i in range(1,n):
        x,y,bw,bh,area=map(int,stats[i])
        if area>=max(18,int(h*w*.00015)) and .012*w<=bw<=.16*w and .025*h<=bh<=.085*h: boxes.append((x,y,bw,bh))
    boxes.sort()
    digits=[]
    for x,y,bw,bh in boxes:
        crop=binary[y:y+bh,x:x+bw]
        square=np.zeros((36,28),np.uint8); resized=cv2.resize(crop,(min(24,crop.shape[1]),min(32,crop.shape[0])))
        yy=(36-resized.shape[0])//2; xx=(28-resized.shape[1])//2; square[yy:yy+resized.shape[0],xx:xx+resized.shape[1]]=resized
        digits.append(square)
    return digits

def collect_verified(db_path=ROOT/'data'/'play2win.sqlite3',out_dir=DATA):
    """Rebuild the labelled crop set from verified result cards.

    Older versions appended on every run, so repeated collection produced 92
    rows from only 22 attempts (46 duplicates) - the same screenshot counted
    several times. The manifest is now rewritten from the database each time,
    one row per (attempt, digit), and orphaned crops are removed.
    """
    out_dir=Path(out_dir); out_dir.mkdir(parents=True,exist_ok=True)
    c=sqlite3.connect(f'file:{Path(db_path).resolve().as_posix()}?mode=ro',uri=True)
    rows=c.execute("select id,score,score_source from attempts where status='complete' and mode='ranked' and score_verified=1 and score is not null").fetchall(); c.close()
    manifest=out_dir/'labels.csv'; entries=[]; used=set()
    for aid,score,source in rows:
        if aid in used: continue
        path=ROOT/'data'/'results'/f'attempt_{aid}_result.png'
        if not path.exists(): continue
        frame=cv2.imread(str(path))
        if frame is None: continue
        glyphs=segment_score(frame); text=str(score)
        if len(glyphs)!=len(text): continue
        used.add(aid)
        for idx,(glyph,label) in enumerate(zip(glyphs,text)):
            gp=out_dir/f'attempt_{aid}_{idx}_{label}.png'; cv2.imwrite(str(gp),glyph)
            entries.append([aid,idx,label,str(gp),source])
    with manifest.open('w',newline='',encoding='utf-8') as f:
        wr=csv.writer(f); wr.writerow(['attempt_id','digit_index','label','image_path','source']); wr.writerows(entries)
    keep={Path(e[3]).name for e in entries}
    for p in out_dir.glob('attempt_*.png'):
        if p.name not in keep: p.unlink()
    return {'verified_attempts_in_db':len(rows),'attempts_used':len(used),'digit_samples':len(entries),'manifest':str(manifest)}

def train(manifest=DATA/'labels.csv',epochs=20,seed=31):
    import torch
    from torch import nn
    from torch.utils.data import DataLoader,TensorDataset
    rows=list(csv.DictReader(Path(manifest).open(encoding='utf-8')))
    if len(rows)<100: raise RuntimeError(f'Need at least 100 verified digit crops before CNN training; found {len(rows)}')
    aids=sorted({int(r['attempt_id']) for r in rows}); random.Random(seed).shuffle(aids); cut=max(1,int(len(aids)*.8)); train_ids=set(aids[:cut])
    X=[]; y=[]; groups=[]; order=[]
    for r in rows:
        im=cv2.imread(r['image_path'],cv2.IMREAD_GRAYSCALE)
        if im is None: continue
        X.append(im.astype(np.float32)[None]/255.); y.append(int(r['label'])); groups.append(int(r['attempt_id']))
        order.append((int(r['attempt_id']),int(r['digit_index'])))
    X=torch.tensor(np.asarray(X)); y=torch.tensor(y,dtype=torch.long); groups=np.asarray(groups)
    tr=torch.tensor(np.isin(groups,list(train_ids))); va=~tr
    class Net(nn.Module):
        def __init__(self):
            super().__init__(); self.net=nn.Sequential(nn.Conv2d(1,16,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(16,32,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.Flatten(),nn.Linear(32*9*7,64),nn.ReLU(),nn.Linear(64,10))
        def forward(self,x): return self.net(x)
    model=Net(); opt=torch.optim.Adam(model.parameters(),lr=1e-3); lossf=nn.CrossEntropyLoss()
    ds=DataLoader(TensorDataset(X[tr],y[tr]),batch_size=32,shuffle=True)
    for _ in range(epochs):
        model.train()
        for xb,yb in ds: opt.zero_grad(); lossf(model(xb),yb).backward(); opt.step()
    model.eval()
    with torch.no_grad(): pred=model(X[va]).argmax(1).numpy()
    yv=y[va].numpy(); acc=float((pred==yv).mean()) if len(yv) else None
    per_digit={}
    for d in range(10):
        mask=yv==d
        if mask.any():
            per_digit[str(d)]={'support':int(mask.sum()),'correct':int((pred[mask]==d).sum()),
                               'accuracy':round(float((pred[mask]==d).mean()),4)}
    # Full-score accuracy: rebuild the whole number per held-out attempt, in
    # digit order, so a single misread digit fails the attempt.
    va_positions=np.flatnonzero(np.asarray(va))
    sorted_va=sorted(range(len(va_positions)),key=lambda i:int(va_positions[i]))
    preds={int(va_positions[i]):int(pred[i]) for i in sorted_va}
    by_attempt={}
    for i,pos in enumerate(sorted_va):
        aid,di=order[int(va_positions[i])]
        by_attempt.setdefault(aid,[]).append((di,int(yv[i]),preds[int(va_positions[i])]))
    full_ok=0; digit_len_ok={1:[0,0],2:[0,0],3:[0,0]}; mismatches=[]
    for aid,items in sorted(by_attempt.items()):
        items.sort(); truth=''.join(str(t) for _,t,_ in items); guess=''.join(str(p) for _,_,p in items)
        bucket=digit_len_ok.setdefault(len(items),[0,0]); bucket[1]+=1
        if truth==guess: bucket[0]+=1; full_ok+=1
        else: mismatches.append({'attempt_id':aid,'truth':truth,'predicted':guess})
    full_acc=full_ok/len(by_attempt) if by_attempt else None
    MODEL.mkdir(parents=True,exist_ok=True)
    report={'samples':len(y),'train_samples':int(tr.sum()),'test_samples':int(va.sum()),
            'train_attempts':len(train_ids),'test_attempts':len(by_attempt),
            'test_digit_accuracy':acc,'per_digit':per_digit,
            'full_score_accuracy':full_acc,'full_score_ok':full_ok,
            'full_score_by_length':{str(k):{'ok':v[0],'total':v[1]} for k,v in sorted(digit_len_ok.items())},
            'full_score_mismatches':mismatches}
    torch.save({'state_dict':model.state_dict(),'digit_accuracy':acc,'full_score_accuracy':full_acc,
                'train_samples':int(tr.sum()),'test_samples':int(va.sum()),
                'test_attempts':sorted(by_attempt)},MODEL/'score_cnn.pt')
    report['model']=str(MODEL/'score_cnn.pt')
    return report

def crossval(manifest=DATA/'labels.csv',folds=5,epochs=40,seed=31):
    """Grouped k-fold accuracy over attempts.

    A single 80/20 split left digits 4, 7 and 9 with no test support, so their
    accuracy was unmeasured. Folding by attempt keeps every digit crop of one
    result card on the same side and gives each digit a turn in test.
    """
    import torch
    from torch import nn
    rows=list(csv.DictReader(Path(manifest).open(encoding='utf-8')))
    if len(rows)<100: raise RuntimeError(f'Need at least 100 verified digit crops before CNN training; found {len(rows)}')
    X=[]; y=[]; groups=[]; order=[]
    for r in rows:
        im=cv2.imread(r['image_path'],cv2.IMREAD_GRAYSCALE)
        if im is None: continue
        X.append(im.astype(np.float32)[None]/255.); y.append(int(r['label'])); groups.append(int(r['attempt_id']))
        order.append((int(r['attempt_id']),int(r['digit_index'])))
    X=torch.tensor(np.asarray(X)); y=torch.tensor(y,dtype=torch.long); groups=np.asarray(groups)
    class Net(nn.Module):
        def __init__(self):
            super().__init__(); self.net=nn.Sequential(nn.Conv2d(1,16,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(16,32,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.Flatten(),nn.Linear(32*9*7,64),nn.ReLU(),nn.Linear(64,10))
        def forward(self,x): return self.net(x)
    aids=sorted({int(a) for a in groups}); random.Random(seed).shuffle(aids)
    fold_of={aid:i%folds for i,aid in enumerate(aids)}
    sample_fold=np.array([fold_of[int(g)] for g in groups])
    preds=np.full(len(y),-1)
    per_fold=[]
    for f in range(folds):
        te=sample_fold==f; tr=~te
        model=Net(); opt=torch.optim.Adam(model.parameters(),lr=1e-3); lossf=nn.CrossEntropyLoss()
        for _ in range(epochs):
            model.train(); perm=torch.randperm(int(tr.sum()))
            for i in range(0,len(perm),32):
                idx=torch.from_numpy(np.flatnonzero(tr))[perm[i:i+32]]
                opt.zero_grad(); lossf(model(X[idx]),y[idx]).backward(); opt.step()
        model.eval()
        with torch.no_grad(): preds[te]=model(X[te]).argmax(1).numpy()
        by={}
        for i in np.flatnonzero(te):
            aid,di=order[int(i)]; by.setdefault(aid,[]).append((di,int(y[i]),int(preds[i])))
        ok=sum(1 for items in by.values() if ''.join(str(t) for _,t,_ in sorted(items))==''.join(str(p) for _,_,p in sorted(items)))
        per_fold.append({'fold':f,'attempts':len(by),'samples':int(te.sum()),'full_score_ok':ok,'full_score_accuracy':ok/len(by) if by else None})
    yv=y.numpy()
    per_digit={}
    for d in range(10):
        mask=yv==d
        if mask.any():
            per_digit[str(d)]={'support':int(mask.sum()),'correct':int((preds[mask]==d).sum()),
                               'accuracy':round(float((preds[mask]==d).mean()),4)}
    by={}
    for i in range(len(y)):
        aid,di=order[i]; by.setdefault(aid,[]).append((di,int(yv[i]),int(preds[i])))
    full_ok=0; by_len={}; mism=[]
    for aid,items in sorted(by.items()):
        items.sort(); truth=''.join(str(t) for _,t,_ in items); guess=''.join(str(p) for _,_,p in items)
        bucket=by_len.setdefault(len(items),[0,0]); bucket[1]+=1
        if truth==guess: bucket[0]+=1; full_ok+=1
        else: mism.append({'attempt_id':aid,'truth':truth,'predicted':guess})
    return {'folds':folds,'samples':int(len(y)),'attempts':len(by),
            'digit_accuracy':round(float((preds==yv).mean()),4),
            'per_digit':per_digit,
            'full_score_accuracy':round(full_ok/len(by),4) if by else None,
            'full_score_ok':full_ok,'full_score_by_length':{str(k):{'ok':v[0],'total':v[1]} for k,v in sorted(by_len.items())},
            'per_fold':per_fold,'full_score_mismatches':mism}

def main():
    p=argparse.ArgumentParser(); p.add_argument('command',choices=['collect','train','cv','collect-manual','train-manual']); p.add_argument('--epochs',type=int,default=20); a=p.parse_args()
    result={'collect':collect_verified,'train':lambda:train(epochs=a.epochs),'cv':lambda:crossval(epochs=a.epochs),
            'collect-manual':collect_manual_corrections,'train-manual':lambda:train_manual_corrections(epochs=a.epochs)}[a.command]()
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
