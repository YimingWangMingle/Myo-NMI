"""If early falls persist after the reward audit, change the training reset schedule only."""
from followup import *
FACTORS=('revisit','stratify')
def order(seed):
    f=bank('train')['fraction']
    bins=(f*6).astype(int)
    rng=np.random.default_rng(np.random.SeedSequence([seed,641]))
    pools=[list(rng.permutation(np.flatnonzero(bins==k))) for k in range(6)]
    perm=[int(pool.pop()) for _ in range(max(map(len,pools))) for pool in pools if pool]
    assert len(perm)==96 and sorted(perm)==list(range(96))
    return perm
class Pick:
    def __init__(self,i):self.i=i
    def integers(self,n):
        if n!=96:raise ValueError('wrong bank')
        return self.i
class Coverage(FollowupLane):
    def collect(self,job):
        self.lane=job[0]
        if job[4] is None:self.resets=0;self.seen=[];self.lengths=[]
        return super().collect(job)
    def reset(self,c,horizon):
        rng=self.rng
        if 'stratify' in c['repair']:
            # Consume the usual draw so policy sampling keeps its own stream.
            rng.integers(len(self.b['state']))
            self.rng=Pick(c['order'][(LANES*self.resets+self.lane)%96])
        if 'revisit' in c['repair']:
            horizon=5 if self.resets<12 else 30 if self.resets<14 else 90
        try:super().reset(c,horizon)
        finally:self.rng=rng
        self.resets+=1;self.seen.append(self.i);self.lengths.append(horizon)
    def snapshot(self):
        row=super().snapshot()
        row['local'].update(resets=self.resets,seen=list(self.seen),lengths=list(self.lengths))
        return row
def configuration(q):
    reg=[v for v in q['repairs'] if v not in FACTORS]
    c=training_config(dict(q,repairs=reg))
    c.update(repair=q['repairs'],coverage_code=sha(__file__),
             order=order(q['seed']) if 'stratify' in q['repairs'] else None,
             schedule='first 12 episodes 5 s, next 2 episodes 30 s, then 90 s per lane' if 'revisit' in q['repairs'] else 'parent horizon')
    return c
def evidence(q):
    mode=q['mode'];best=q['best'][mode]['id']
    repeated=[r for r in q['jobs'] if r['init']==best and r['mode']==mode]
    rows=[]
    for r in repeated:
        path=STAGE/'checkpoints'/H/r['id']/'history.json'
        s=read(path)
        assert len(s)*BATCH==W['aligned_steps']
        entries=LANES+sum(t['completed']+t['falls'] for t in s)
        rows.append(dict(job=r['id'],episode_entries=entries,unique_upper_bound=min(96,entries),
                    short_falls=sum(t['falls_windows'][0] for t in s),
                    long_blocks=sum(t['horizon']==90 for t in s),starts=96))
    if rows:table(HISTORY/f'{best}-coverage.csv',rows)
    return (len(rows)>=3 and sum(r['unique_upper_bound']<96 for r in rows)>=3
            and read(SH/best/'gate.json')['startup_falls']>0)
def summarize_coverage(ck):
    z=load_ck(torchlib(),ck)
    a=[x['local'] for x in z['lanes']]
    ids=[j for t in a for j in t['seen']]
    lengths=[j for t in a for j in t['lengths']]
    assert len(ids)==len(lengths)
    put(ck.parent/'coverage.json',dict(entries=len(ids),unique=len(set(ids)),duration_histogram={
        str(h):lengths.count(h) for h in (5,30,90)},source_indices=ids,policy=sha(ck.with_suffix('.npz')),
        note='nominal optimizer log horizon is superseded by actual episode limits here'))
def run_study():
    verify_start()
    q=read(QUEUE)
    if q['complete'] or q.get('coverage_done'):return
    if not q.get('coverage_active'):
        if q.get('remaining_hypotheses') is not False or not q['needs_audit']:raise ValueError('reward audit still open')
        if not evidence(q):return
        q.update(coverage_active=True,coverage_tested=[],needs_audit=False,remaining_hypotheses=True)
        put(QUEUE,q)
    while not q['complete']:
        peers=wait_peers()
        if H=='B' and len(q['jobs'])>=peers['main_planned']:
            if peers['main_done']:q['complete']=True;put(QUEUE,q);return
            time.sleep(30);continue
        mode=q['mode'];best=q['best'][mode]
        if q.get('coverage_pending') is None:
            fact=next((key for key in FACTORS if key not in q['coverage_tested']+best['repairs']),None)
            if not fact:
                q.update(coverage_active=False,coverage_done=True,needs_audit=True,remaining_hypotheses=False)
                put(QUEUE,q);status('root_cause_review',added=q['added'],best=q['best']);return
            q.update(coverage_pending=fact,source=best['id'],repairs=best['repairs']+[fact],pending_change=True,needs_audit=False,stalls=0)
            q['coverage_tested'].append(fact);put(QUEUE,q)
        job=f"{q['branch']}-{q['next_id']:03}-{mode}"
        c=configuration(q)
        status('training',task=job,added=q['added'],parent=q['source'],repair=q['repairs'],workers=capacity()['workers'])
        ht.ENV=Coverage(mode)
        ck=train(c,file_for(q),STAGE/'checkpoints'/H/job)
        summarize_coverage(ck)
        wait_peers();status('development',task=job,added=q['added']+W['aligned_steps'])
        g=batch(job,mode,ck.with_suffix('.npz'),.9)
        q['coverage_pending']=None
        q=update(q,job,g,c)
        status('recorded',task=job,added=q['added'],metrics=summary(g))
        if q['mode']!=mode or q['complete']:
            q.update(coverage_done=True,coverage_active=False)
            put(QUEUE,q)
            if not q['complete']:run()
            else:status('A1_branch_finished',best=q['best'],added=q['added'])
            return
if __name__=='__main__':
    if sys.argv[1:]!=['--resume']:raise SystemExit('supply --resume')
    with lock(ROOT/'ops/locks/A1'):run_study()
