"""H1 decisions use 24 unfiltered development rows. No formal split is reachable."""
from p0r_conf import hard,key,summarize
import numpy as np
from p0r_auto import fingerprint

def qualifies(s):
    return s['n']==24 and s['passed']>=22 and s['bad']==0
def reasons(r):
    z=[]
    if r['fall']:z.append('fall')
    if not r['completed']:z.append('short')
    if r['resets']!=1:z.append('reset')
    if not .81<=r['speed']<=.99:z.append('speed')
    if r['alt']<4:z.append('contact')
    if r['abs_dy']>1:z.append('drift')
    if r['gap']>50:z.append('gap')
    if r['hinge']:z.append('hinge')
    if not r['hard'] or r['motor']!=0 or r['peak_actual_torque']!=0:z.append('actuator')
    assert (not z)==r['passed']
    return z
def measure(rows):
    assert len(rows)==24 and sorted(v['index'] for v in rows)==list(range(24))
    assert len({v['human'] for v in rows})==1 and len({v['start_sha'] for v in rows})==24
    assert all(v['split']=='wide' and v['mode']=='passive' and v['finite'] and
               v['steps']==v['checked_torque_substeps'] and v['peak_actual_torque']==0 for v in rows)
    for v in rows:reasons(v)
    q=summarize(rows)
    q.update(fall5_20=sum(v['fall'] and 5<=v['seconds']<20 for v in rows),
        fall20_90=sum(v['fall'] and v['seconds']>=20 for v in rows),
        survived20=sum(v['seconds']>=20 for v in rows),survived60=sum(v['seconds']>=60 for v in rows),
        outside_speed=sum(v['completed'] and not .81<=v['speed']<=.99 for v in rows),
        drift=sum(v['completed'] and v['abs_dy']>1 for v in rows),peak_gap=max(v['gap'] for v in rows),
        gap_over=sum(v['gap']>50 for v in rows),hinge=max(v['hinge'] for v in rows),
        motor=max(v['motor'] for v in rows),positive=sum(v['completed'] and v['dy']>1 for v in rows),
        negative=sum(v['completed'] and v['dy']< -1 for v in rows))
    assert q['early']+q['fall5_20']+q['fall20_90']+q['completed']==24
    return q
def paired(ref,new):
    q={r['index']:r for r in ref};rows=[]
    for v in new:
        b=q[v['index']];assert b['start_sha']==v['start_sha'] and b['source']==v['source']
        rows.append(dict(index=v['index'],before=b['passed'],after=v['passed'],both_full=b['completed'] and v['completed'],
           dt=v['seconds']-b['seconds'],speed_change=v['speed']-b['speed'],abs_dy_change=v['abs_dy']-b['abs_dy']))
    return rows
def select(candidates):
    good=[v for v in candidates if v and qualifies(v['score'])]
    return max(good,key=lambda v:(key(v['score']),v['host']=='A')) if good else None
def next_action(local,other,pending=False,stop=False):
    if stop:return 'stop'
    if pending:return 'verify'
    cand=select([local,other])
    if not cand:return 'train'
    if not other or cand['host']==local['host']:return 'waiting'
    return 'receive'
def dominant(s,opt):
    if s['bad']:return 'gap'
    if opt['pi_batches']<2 or opt['kl']>.08 or opt['saturation']>.52:return 'optim'
    counts={'early':s['early']+s['fall5_20'],'late':s['fall20_90'],'heading':s['drift'],'speed':s['outside_speed']}
    return max(counts,key=counts.get)
def progress(prev,now):
    def score(window,k):return float(np.mean([r['score'][k] for r in window]))
    def drift(window):
        y=[r['score']['med'] for r in window if r['score']['med'] is not None]
        return np.median(y) if y else None
    a,b=drift(prev),drift(now)
    return bool(score(now,'passed')>score(prev,'passed') or score(now,'survived60')>score(prev,'survived60') or
      (a is not None and b is not None and b<a-.01 and score(now,'completed')>=score(prev,'completed')))
def revise(history,c,host,peer,changes):
    n=len(history);last=history[-1]
    keep=(dict(c),None)
    if n<8 or n%4:return keep
    trend=progress(history[-8:-4],history[-4:])
    prev_best=max([r['score'] for r in history[:-4]],key=key)
    improved=any(key(r['score'])>key(prev_best) for r in history[-4:])
    # Preserve the stronger *running* line, using the same safety-first ranking
    # as the immutable all-time winner. A stale snapshot must not mask regressions.
    current=max([q['score'] for q in history[-4:]],key=key)
    other=(peer.get('window_best') or peer.get('best')) if peer else None
    explore=('B' if (n//4)%2==0 else 'A')
    if other and key(current)!=key(other['score']):
        better=key(current)>key(other['score'])
        explore=('B' if host=='A' else 'A') if better else host
    # Classify the leading failure over a full four-node window. A single KL stop
    # close to the trust threshold is not evidence of optimizer collapse.
    group=history[-4:]
    scores={k:sum(q['score'][k] for q in group) for k in
        ('bad','early','fall5_20','fall20_90','drift','outside_speed')}
    stats={k:float(np.mean([q['optimization'][k] for q in group])) for k in ('pi_batches','kl','saturation')}
    why=dominant(scores,stats)
    if scores['bad'] and not last['score']['bad']:why=dominant(dict(scores,bad=0),stats)
    event=dict(node=n,host=host,parent=last['sha'],prior=last['score'],reason=why,totals=scores,updates=stats,improved=improved,trend=trend,
               exploration=explore,window=n//4,peer=peer.get('added') if peer else None,action='hold')
    unsafe=sum(q['score']['bad']>0 for q in history[-8:])
    event.update(window_passed=current['passed'],window_bad=current['bad'],unsafe_last8=unsafe)
    # Never promote trends from isolated weights to a change in the acceptance gate.
    if unsafe==8 and why=='gap' and not improved:
        event['note']='eight isolated snapshots: no admissible improvement in two windows'
        # Retain raw trends for the report. A higher score on a still-isolated
        # model alone cannot cancel the test of an unresolved strap problem.
        prior=sum(q['score']['bad'] for q in history[-8:-4])
        event.update(raw_trend=trend,previous_bad=prior)
        if scores['bad']>=prior and history[-8]['config_hash']==last['config_hash']:
            trend=False
            event['trend']=False
        if not other or not other['score']['bad']:explore=host
        event['exploration']=explore
    if trend or improved or explore!=host:return dict(c),event
    # Change just one dimension of the continuation, never reinitialize its policy.
    plan={'early':[('early_weight',[4.]),('startup_mix',[.35]),('early_weight',[8.,2.,12.]),('survival',[.5,1.,1.8])],
       'late':[('recovery',[.20,.28,.15,.35]),('survival',[.5,1.2,2.])],
       'heading':[('stride_gain',[25.,60.,120.,200.]),('track_gain',[1.,3.,8.]),('heading',[10.,25.,50.])],
       'speed':[('speed_reward',[4.]),('pace_mix',[.7,1.]),('speed_reward',[6.,9.,12.])],
       'gap':[('gap_gain',[4.,8.]),('gap_onset',[1.5]),('long',[.12]),('gap_onset',[3.]),
              ('startup_weight',[4.]),('startup_mix',[.45]),('lr',[2.5e-6]),('startup_weight',[8.]),
              ('gap_gain',[12.,2.]),('long',[.25]),('startup_mix',[.6])],
       'optim':[('lr',[2.5e-6,1.5e-6,1.e-6,3.5e-6]),('std',[.12,.18,.1,.21])]}
    attempts={r['config_hash'] for r in history}
    tried={(r['decision']['field'],r['decision']['new']) for r in history
        if (r.get('decision') or {}).get('action')=='change' and r['decision']['reason']==why}
    tests=plan[why]+plan['optim']+plan['heading']+plan['early']+plan['late']+plan['speed']
    for field,values in tests:
        for value in values:
            if (field,value) in tried:continue
            proposal=dict(c,**{field:value})
            if value==c.get(field,0.) or fingerprint(proposal) in attempts:continue
            event.update(action='change',field=field,old=c.get(field,1. if field=='startup_weight' else 0.),new=value,hash=fingerprint(proposal))
            return proposal,event
    event.update(action='review')
    return dict(c),event
