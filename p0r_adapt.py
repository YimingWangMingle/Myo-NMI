"""Plan the next ten trials from development data, without touching the study database."""
from p0r_trial import *
def plan_next():
    if host!='A' or not allow(60,True):return
    book=r/'book'
    if (book/'frozen.json').exists():return
    ledger=get(book/'ledger.json',[])
    runs=[x for x in ledger if x.get('study') and x['params']['mode']=='human']
    j=len(runs)//10+1
    if j<4 or len(runs)%10<7:return
    dest=book/f'human-epoch-{j}.json'
    if dest.exists():return
    recent=get(book/'results.json',{})
    history=[v for v in recent.values() if v.get('config',{}).get('mode')=='human' and v.get('summary')]
    def available(t):
        ref=t['ref']
        return any(all((p/(ref['prefix']+e)).is_file() and sha(p/(ref['prefix']+e))==ref['hashes'][e] for e in ('.pt','.npz')) for p in [r/'outbox',r/'inbox'])
    good=[v for v in history if not v['summary']['bad'] and available(v)]
    if not good:return
    lead=get(r/'leader.json')
    if not lead or not available(lead):return
    q=lead['summary']
    if q['passed']>=.9*q['n']:return
    # Several early falls do not imply early falls dominate the failure count.
    early=q['falls']>0 and q['early']*2>=q['falls']
    survivors=max(good,key=lambda v:(v['summary']['completed'],v['summary']['old'],v['summary']['passed'],-v['summary']['med'] if v['summary']['med'] is not None else -1e5))
    last=[recent.get(x['tid'],{}) for x in runs[-16:]]
    stalled=not any(v.get('id')==lead['id'] for v in last)
    mode=(j-4)%5
    family=['bearing','path','path','coverage','bearing'][mode]
    if early and mode==4:family='coverage'
    alternative=mode in (1,4) and stalled and survivors['summary']['completed']>q['completed']+2
    base=survivors if alternative else lead
    c={k:base['config'][k] for k in DEFAULTS}
    c.update(seed=5601+j,workers=8,budget=65536)
    if family=='coverage':
        c['balanced']=True
    elif mode in (1,2,4) and stalled:
        c['width']=max(67,c['width'])
    if family=='bearing':
        c['bank_ratio']=.7 if early else max(.3,c['bank_ratio'])
    if j>=9:
        # After repeated short episodes, lengthen training exposure by reducing exploration.
        # Use separate cohorts to retain the same search dimensionality.
        family=('path','bearing','coverage','path')[j%4]
        c.update(policy_std=(.25,.25,.5,.125)[j%4],sampler_sha=sha(BASE/'p0r_late.py'),horizon=90)
        if j%4==2:c['balanced']=True
        if j>=13 and j%4==0:c['switch']=0
    support=r/'outbox'/'support.npz'
    if j>=12 and support.exists() and j%4!=3:
        c.update(support_sha=sha(support),support_code=sha(BASE/'p0r_support.py'),
                 balanced=False,bank_ratio=.7,horizon=90,policy_std=.25)
        if j%4==0:family='path'
        if j%4==1:family='coverage'
        if j%4==2:family='bearing'
    spec=dict(family=family,params=c,refs={'human':base['ref']},evidence=dict(cutoff=iso(),count=len(runs),
        reason='contact coverage' if family=='coverage' else 'step-average heading' if family=='bearing' else 'position and smoothed velocity',
        incumbent=lead['id'],summary=q,alternative=alternative,stalled=stalled,parent=base['id']))
    tmp=dest.with_suffix('.decision')
    dump(tmp,spec)
    try:os.link(tmp,dest)
    except FileExistsError:pass
    tmp.unlink()
if __name__=='__main__':plan_next()

