"""Resumable A1 branch queue. A owns the experiment and B owns its direct-control checkpoints."""
from human_train import *
import traceback
HISTORY=STAGE/'manifest'/H
QUEUE=HISTORY/'queue.json'
ROOT_STATUS=ROOT/'ops/status.json'
LOCKED=STAGE/'configs/training.json'
def verify_start():
    preflight();lease(600);field()
    cfg=read(LOCKED)
    assert signature()==cfg['signatures'] and sha(ROOT/'reference/dev_reference.npz')==cfg['reference']
    assert read(START)['sha256']==cfg['cohort']
    gate0=read(A0/'gate.json');proof=read(ROOT/'A0.receipt.json')
    assert gate0['physics'] and gate0['protocol']==sha(HERE/'protocol.yaml')
    assert proof['remote_verified'] and proof['local_verified'] and proof['gate']==sha(A0/'gate.json')
    if (HISTORY/'prior.json').exists():
        assert read(HISTORY/'reassessed.json')['protocol']==gate0['protocol'] and QUEUE.exists()
    assert set(clean_bank()['source']).isdisjoint(set(bank('train')['source']))
    test=read(STAGE/'smoke'/H/'passed.json')
    assert test['resume_exact'] and test['code']==signature()
    for feat in (1.25,.9):
        mode='bare' if H=='A' else 'passive'
        gate=read(SH/f'baseline-{mode}-{feat}/gate.json')
        assert gate['n']==24 and gate['weights']==sha(SEED/'h1_selected.npz')
def status(name,**more):
    record=dict(at=time.time(),stage='A1',role=H,job=name,**more)
    put(ROOT_STATUS,record)
    print(jsonstr(record).strip().replace('\n',' '),flush=True)
def wait_peers():
    while True:
        lease(600)
        p=ROOT/'ops/cluster.json'
        if p.exists():
            data=read(p)
            if 0<=time.time()-data['at']<180 and data['both'] and data['free_min']>=8 and data['remaining']>600:
                return data
        status('waiting_peer_check')
        time.sleep(25)

def diagnosis(rec,history):
    rank=[('startup',rec['startup_falls']*5),('drift',rec['drift_errors']+rec['speed_errors']),
          ('gait',rec['alternating_errors']+rec['contact_errors']),
          ('saturation',rec['hard']*1.25),('optimization',int(rec['complete']<12)*50)]
    used=set(history)
    return next((key for key,score in sorted(rank,key=lambda x:-x[1]) if key not in used),None)
def default_queue():
    return dict(next_id=1,role=H,stage='A1',mode='bare' if H=='A' else 'passive',jobs=[],best={},source='H1',
        branch='sequential' if H=='A' else 'direct',stalls=0,repairs=[],tried=[],failed_changes=0,
        added=0,seed=read(LOCKED)['seed'],needs_audit=False,complete=False,pending_change=False)

def file_for(q):
    return A0/'checkpoints/human.pt' if q['source']=='H1' else STAGE/'checkpoints'/H/q['source']/'latest.pt'
def summary(rec):
    return {k:rec[k] for k in ['strict','complete','hard','fall','development_pass','gait','walk','rank','startup_falls','force_errors','drift_errors',
           'speed_errors','alternating_errors','contact_errors','finish_mean_speed','finish_mean_abs_drift','max_excursion','mode']}
def examine(job,mode):
    folder=SH/job/'90';out=[]
    for i in range(24):
        row=read(folder/f'{i:02}.json')
        with np.load(folder/f'{i:02}.npz') as z:
            pairs=z['physics'][:,:,[0,1]]
            bad=np.where(np.any((pairs< -1.134-1e-8)|(pairs>.349+1e-8),axis=(1,2)))[0]
            hit=z['hit'];ev=np.argwhere(hit[501:])
            repeat=(int(np.count_nonzero(np.diff(ev[:,1])==0)) if len(ev)>1 else 0)
            onset=np.argwhere(hit)[:4].tolist()
            out.append(dict(i=i,q0_ankles=np.degrees(pairs[0,:,0]),first_over_s=float(bad[0]*DT) if len(bad) else None,
                   early_fall=row['fall'] and row['elapsed_s']<5,heading=row['initial_heading_deg'],
                   duplicate_events=repeat,initial_events=onset,drift=row['lateral_m'],errors=row['errors']))
    put(HISTORY/(job+'-audit.json'),dict(mode=mode,rows=out,signatures=signature(),
           reasons=dict(under_20ms=sum(x['first_over_s'] is not None and x['first_over_s']<.02 for x in out),
                        duplicate_onsets=sum(x['duplicate_events']>0 for x in out))))
    return out
def update(q,id,gate,c):
    mode=q['mode'];best=q['best'].get(mode)
    won=not best or gate['rank']>best['rank']
    rec=dict(id=id,init=q['source'],mode=mode,added=W['aligned_steps'],policy=gate['weights'],
             performance=summary(gate),changed=c['repair'],improved=won)
    q['jobs'].append(rec);q['next_id']+=1;q['added']+=W['aligned_steps']
    if won:
        q['best'][mode]=dict(id=id,rank=gate['rank'],repairs=c['repair'],passed=gate['development_pass'])
        q['stalls']=0;q['failed_changes']=0;q['tried']=[]
    else:
        q['stalls']+=1
        if q['pending_change']:q['failed_changes']+=1
    q['source']=id
    if q['pending_change'] and not won:
        q['source']=q['best'][mode]['id']
        q['repairs']=q['best'][mode]['repairs']
    q['pending_change']=False
    if H=='A' and (gate['development_pass'] or mode=='mass'):
        if mode=='passive':
            q['complete']=True
        else:
            q.update(mode='mass' if mode=='bare' else 'passive',stalls=0,repairs=[],failed_changes=0,tried=[])
    elif q['stalls']>=3:
        best=q['best'][mode]
        q['source']=best['id']
        fix=diagnosis(gate,q['tried']+best['repairs'])
        if q['failed_changes']>=3 or not fix:
            examine(best['id'],mode)
            q['needs_audit']=True
        if fix:
            q.update(repairs=best['repairs']+[fix],pending_change=True,stalls=0)
            q['tried'].append(fix)
            if q['needs_audit']:
                q['needs_audit']=False
                rec['audit_followup']=fix
        else:q['needs_audit']=True
        rec['rollback']=best['id'];rec['next_change']=fix
    put(HISTORY/(id+'.json'),rec)
    put(QUEUE,q)
    return q
def fresh_plan(q,metrics=None):
    """Avoid exact replay of the same parent, mode, repair and training seed after rollback."""
    mode=q['mode']
    used=[r['changed'] for r in q['jobs'] if r['init']==q['source'] and r['mode']==mode]
    if q['repairs'] not in used:return True
    best=q['best'][mode];q['source']=best['id']
    if metrics is None:metrics=read(SH/best['id']/'gate.json')
    base=best['repairs']
    excluded=list(q['tried'])+base
    for r in q['jobs']:
        if r['mode']==mode and r['init']==q['source'] and r['changed'][:-1]==base and r['changed']:
            excluded.append(r['changed'][-1])
    fix=diagnosis(metrics,excluded)
    if not fix:
        q['needs_audit']=True
        return False
    q.update(repairs=base+[fix],pending_change=True,stalls=0)
    q['tried'].append(fix)
    return True
def dispatch():
    lease(600)
    mode='bare' if H=='A' else 'passive'
    if not (SH/f'baseline-{mode}-0.9/gate.json').exists():
        calibrate()
        for f in (1.25,.9):batch(f'baseline-{mode}-{f}',mode,SEED/'h1_selected.npz',f)
    if not (STAGE/'smoke'/H/'passed.json').exists():resume_test()
    verify_start()
    q=read(QUEUE) if QUEUE.exists() else default_queue()
    put(QUEUE,q)
    while not q['complete'] and not q['needs_audit']:
        peers=wait_peers()
        if H=='B' and len(q['jobs'])>=peers.get('main_planned',1):
            if peers.get('main_done',False):q['complete']=True;put(QUEUE,q);break
            status('waiting_matched_budget',added=q['added'])
            time.sleep(30);continue
        if not fresh_plan(q):
            examine(q['source'],q['mode'])
            put(QUEUE,q)
            break
        put(QUEUE,q)
        i=q['next_id'];mode=q['mode'];job=f'{q["branch"]}-{i:03}-{mode}'
        dest=STAGE/'checkpoints'/H/job
        mode_cfg=config(mode,q['seed'],q['repairs'])
        status('training',task=job,added=q['added'],parent=q['source'],repair=q['repairs'],workers=capacity()['workers'])
        ck=train(mode_cfg,file_for(q),dest)
        wait_peers()
        status('development',task=job,added=q['added']+W['aligned_steps'])
        gate=batch(job,mode,ck.with_suffix('.npz'),.9)
        q=update(q,job,gate,mode_cfg)
        status('recorded',task=job,added=q['added'],metrics=summary(gate))
    if q['needs_audit']:status('root_cause_review',added=q['added'],best=q['best'])
    else:status('A1_branch_finished',added=q['added'],best=q['best'])
if __name__=='__main__':
    if sys.argv[1:]!=['--resume']:raise SystemExit('run --resume')
    try:
        with lock(ROOT/'ops/locks/A1'):dispatch()
    except Exception as e:
        status('exception',error=type(e).__name__)
        traceback.print_exc();raise
