"""Training-only early loss-of-balance experiments after an audited A1 plateau."""
from sustain import fresh
from loading_study import *
COHORTS=('h1','sequential-027-bare','sequential-037-bare')
ARMS=('low_com','fast_com','short_practice')
SPECS={'low_com':dict(scale=.04,weight=3.),'fast_com':dict(scale=.25,weight=3.),
       'short_practice':dict(five_s_batches=32,thirty_s_batches=12)}
def center(m,d,p):
    mj.mj_subtreeVel(m,d)
    return (float(d.subtree_com[p,2]),float(d.subtree_linvel[p,0]))
def association(x,bad,legal):
    a=x[legal&bad];b=x[legal&~bad]
    if len(a)<3 or len(b)<3:raise ValueError('insufficient examples')
    pairs=(a[:,None,:]-b[None,:,:])*[-1,1]
    return dict(n_bad=len(a),n_rest=len(b),bad=np.median(a,0),rest=np.median(b,0),
                concordance=((pairs>0)+.5*(pairs==0)).mean(axis=(0,1)))
def exposure(history):
    assert len(history)*BATCH==W['aligned_steps'] and all(v['horizon']==90 for v in history)
    count=int(sum(row['falls_windows'][0] for row in history))
    return dict(early=count,steps=W['aligned_steps'],upper_fraction=count*5*HZ/W['aligned_steps'])
def prove(folder):
    b=bank('train');e=environment('bare',b)
    fp=sha(SEED/'train.npz')
    x=[];score=[];signatures=[];initial={}
    for i in range(96):
        e.reset(i)
        x.append(center(e.m,e.d,e.m.body('pelvis').id))
    x=np.asarray(x)
    assert x.shape==(96,2) and np.isfinite(x).all()
    for name in COHORTS:
        w=SEED/'h1_selected.npz' if name=='h1' else STAGE/'checkpoints/A'/name/'latest.npz'
        checkpoint=sha(w)
        rows=[];dig=[]
        for i in range(96):
            p=folder/name/f'{i:02}.json'
            r=read(p)
            assert r['weights']==checkpoint and r['index']==i and r['source']==b['source'][i] and r['starts']==fp
            assert r['mode']=='bare' and r['train_only'] and not r['selection'] and r['single_reset']
            assert r['version']==P['version'] and r['init_hash']==initial.setdefault(i,r['init_hash'])
            rows.append(r);dig.append(sha(p))
        bad=np.array([r['fall'] and r['elapsed_s']<5 for r in rows])
        legal=np.array([not r['initial_over'] for r in rows])
        score.append(dict(cohort=name,checkpoint=checkpoint,**association(x,bad,legal)))
        signatures.append(hashlib.sha256(''.join(dig).encode()).hexdigest())
    assert len(set(r['checkpoint'] for r in score))==3
    percentiles=np.percentile(x,[10,90],axis=0)
    h=STAGE/'checkpoints/A'/COHORTS[-1]/'history.json'
    bounds=exposure(read(h))
    directions=np.array([v['concordance'] for v in score]).min(axis=0)
    return dict(train=fp,source=signatures,scans=score,ranked=False,cut=[percentiles[0,0],percentiles[1,1]],
                history=sha(h),exposure=bounds,code=sha(__file__),specs=SPECS,
                eligible=[bool(v>.70) for v in directions]+[bool(bounds['early']>=20 and bounds['upper_fraction']<.1)])
def penalty(arm,z,v,cut):
    if arm=='low_com':gap=cut[0]-z
    elif arm=='fast_com':gap=v-cut[1]
    else:raise ValueError('wrong factor')
    spec=SPECS[arm]
    return spec['weight']*min(3.,(max(0.,gap)/spec['scale'])**2)/HZ
def schedule(n):
    a=SPECS['short_practice']
    return 5 if n<a['five_s_batches'] else 30 if n<sum(a.values()) else 90
class Balance(Loading):
    def collect(self,job):
        previous=job[4]
        n=0 if previous is None else previous['local']['batches']
        self.next_batch=n+1
        if 'short_practice' in job[1]['balance']:job=(*job[:5],schedule(n))
        return super().collect(job)
    def snapshot(self):
        x=super().snapshot()
        x['local']['batches']=self.next_batch
        return x
    def reward(self,integral):
        v=super().reward(integral)
        e=self.e
        if e.tick<=HZ*2:
            for k in self.c['balance']:
                if k!='short_practice':
                    z,speed=center(e.m,e.d,e.m.body('pelvis').id)
                    v[0]-=penalty(k,z,speed,self.c['balance_cut'])
        return v
def setup(q,proof):
    keys=q['repairs']
    prior=[k for k in keys if k not in ARMS]
    c=cfg(dict(q,repairs=prior))
    active=[k for k in keys if k in ARMS]
    if 'short_practice' in active and 'revisit' in prior:raise ValueError('incompatible horizons')
    if len(set(keys))!=len(keys):raise ValueError('duplicate')
    c.update(repair=keys,balance={k:SPECS[k] for k in active},balance_cut=proof['cut'],
             balance_code=sha(__file__),balance_source=proof['source'],balance_window_s=2)
    if 'short_practice' in active:c['schedule']='5 s for 32 rollout batches then 30 s for 12 and 90 s for 18. Existing episodes finish normally.'
    return c
def suggest(q,proof):
    b=q['best']['bare']
    for k,valid in zip(ARMS,proof['eligible'],strict=True):
        if k=='short_practice' and 'revisit' in b['repairs']:continue
        if valid and k not in b['repairs']+q['balance_tested'] and fresh(q,b['id'],b['repairs']+[k]):return k
    return None
def plan(q,proof):
    if q.get('balance_mark')==q['next_id']:return True
    b=q['best']['bare']
    n=q['next_id']-q['balance_first']
    last=q['jobs'][-1]
    cont=n>0 and last['changed']==b['repairs'] and (last['improved'] or
        (not last.get('rollback') and q['stalls'] in (1,2))) and fresh(q,last['id'],b['repairs'])
    if n>=12:cont=False
    if cont:
        q.update(source=last['id'],repairs=b['repairs'],pending_change=False)
    else:
        examine(b['id'],'bare')
        audit=review(SH/b['id'])
        key=suggest(q,proof) if n<12 else None
        put(HISTORY/f"balance-{q['next_id']:03}.json",dict(audit=audit,source=b['id'],next_factor=key,proof=proof))
        if not key:
            q.update(balance_active=False,balance_done=True,remaining_hypotheses=False,needs_audit=True,
                     repairs=b['repairs'],source=b['id'],pending_change=False)
            put(QUEUE,q)
            status('root_cause_review',added=q['added'],best=q['best'])
            return False
        q['balance_tested'].append(key)
        q.update(source=b['id'],repairs=b['repairs']+[key],pending_change=True,stalls=0)
    q.update(balance_mark=q['next_id'],needs_audit=False,remaining_hypotheses=True)
    put(QUEUE,q)
    return True
def execute_balance():
    verify_start()
    q=read(QUEUE)
    if H!='A':raise ValueError('sequential branch only')
    if q['complete'] or q.get('balance_done'):return
    if not q.get('balance_active'):
        if not (q.get('sustain_done') and q['needs_audit'] and q.get('remaining_hypotheses') is False
                and q['mode']=='bare' and q['best']['bare']['passed'] is False):raise ValueError('previous work still open')
        q.update(balance_active=True,balance_tested=[],balance_first=q['next_id'],failed_changes=0,tried=[])
    proof=prove(STAGE/'support/A/landing')
    put(HISTORY/'balance-proof.json',proof)
    proof=read(HISTORY/'balance-proof.json')
    while q['mode']=='bare' and not q['complete']:
        wait_peers()
        if not plan(q,proof):return
        if not fresh(q,q['source'],q['repairs']):raise ValueError('repeat')
        name=f"{q['branch']}-{q['next_id']:03}-bare"
        c=setup(q,proof)
        status('training',task=name,added=q['added'],parent=q['source'],repair=q['repairs'],workers=capacity()['workers'])
        ht.ENV=Balance('bare')
        ck=train(c,file_for(q),STAGE/'checkpoints'/H/name)
        summarize_coverage(ck)
        wait_peers()
        status('development',task=name,added=q['added']+W['aligned_steps'])
        g=batch(name,'bare',ck.with_suffix('.npz'),.9)
        q=update(q,name,g,c)
        status('recorded',task=name,added=q['added'],metrics=summary(g))
    q.update(balance_active=False,balance_done=True)
    put(QUEUE,q)
    if not q['complete']:run()
    else:status('A1_branch_finished',added=q['added'],best=q['best'])
if __name__=='__main__':
    if sys.argv[1:]!=['--resume']:raise SystemExit('supply --resume')
    with lock(ROOT/'ops/locks/A1'):execute_balance()
