"""Paired activation burden analysis, with starts crossed by training seed for one record."""
from common import *
B=P['gates']['benefit']
SEEDS=tuple(B['seeds'])
def windows(z,interval):
    a,b=interval
    if a<0 or b<=a:raise ValueError('positive interval')
    i,j=[int(round(float(v)*HZ)) for v in interval]
    if len(z['time'])<=j or abs(z['time'][i]-a)>1e-6 or abs(z['time'][j]-b)>1e-6:return None
    d=z['qpos'][j,0]-z['qpos'][i,0]
    by_muscle=z['act2_integral'][i+1:j+1].sum(axis=0)
    if len(by_muscle)!=26 or (by_muscle<0).any() or not np.isfinite(by_muscle).all():raise ValueError('activation')
    plantar=by_muscle[[10,11,23,24]].sum();total=by_muscle.sum()
    return dict(distance=float(d),speed=float(d/(b-a)),per_s=float(total/(b-a)),
          plantar_per_s=float(plantar/(b-a)),other_per_s=float((total-plantar)/(b-a)),
          E=float(total/d) if d>0 else None)
def match(a,b):
    if a['seed']!=b['seed'] or a['source']!=b['source'] or a['init_hash']!=b['init_hash']:
        raise ValueError('pair identity')
    if not (a['strict'] and b['strict']):return None,'strict'
    v,u=a['window'],b['window']
    if not v or not u:return None,'incomplete'
    if min(v['distance'],u['distance'])<=0:return None,'distance'
    if u['E'] is None or u['E']<=0:return None,'zero baseline'
    if abs(v['speed']-u['speed'])>B['speed_diff_m_s']+1e-12:return None,'speed'
    return 100*(1-v['E']/u['E']),'matched'
def bootstrap(matrix):
    """Keep complete rows together. No frame or seed is counted as a new start."""
    a=np.asarray(matrix,dtype=float)
    if a.ndim!=2 or a.shape[1]!=len(SEEDS):raise ValueError('seed count')
    if np.min(np.isfinite(a).sum(axis=0))<B['minimum_pairs_per_seed']:return None
    rng=np.random.default_rng(B['bootstrap_seed'])
    values=[]
    while len(values)<B['bootstrap']:
        picks=rng.integers(0,len(a),size=(B['bootstrap']-len(values),len(a)))
        sets=a[picks]
        counts=np.isfinite(sets).sum(axis=1)
        valid=np.all(counts>0,axis=1)
        estimates=np.nansum(sets[valid],axis=1)/counts[valid]
        values.extend(estimates.mean(axis=1))
    alpha=(1.-B['confidence'])/2
    return np.quantile(values,[alpha,1-alpha],method='linear').tolist()
def result(candidate,control,walk_and_gait,expected=24):
    def group(rows):
        idx={(r['seed'],r['source']):r for r in rows}
        if len(idx)!=len(rows):raise ValueError('duplicate source in seed')
        return idx
    a,b=group(candidate),group(control)
    ids=sorted(set(r['source'] for r in candidate))
    keys={(seed,k) for seed in SEEDS for k in ids}
    if len(ids)!=expected or set(a)!=keys or set(b)!=keys:raise ValueError('incomplete comparison grid')
    delta=np.full((len(ids),len(SEEDS)),np.nan);trace=[];per_seed=[]
    for j,seed in enumerate(SEEDS):
        rows=[(a[seed,i],b[seed,i]) for i in ids]
        for k,(v,u) in enumerate(rows):
            value,reason=match(v,u)
            trace.append(dict(seed=seed,source=ids[k],pct=value,reason=reason))
            if value is not None:delta[k,j]=value
        ok=np.isfinite(delta[:,j])
        per_seed.append(dict(seed=seed,n=int(ok.sum()),unmatched=1-ok.mean(),
            mean=float(delta[ok,j].mean()) if ok.any() else None,strict=[sum(int(x[i]['strict']) for x in rows) for i in range(2)],
            falls=[sum(int(x[i]['fall']) for x in rows) for i in range(2)]))
    ci=bootstrap(delta)
    direction=sum(1 for s in per_seed if s['mean'] is not None and s['mean']>0)
    safety=all(s['strict'][0]>=s['strict'][1] and s['falls'][0]<=s['falls'][1] for s in per_seed)
    safe=not any(r['hard'] for r in candidate+control)
    if ci is None:status='insufficient pairs'
    elif walk_and_gait and safe and safety and ci[0]>B['ci_lower_gt'] and direction>=B['positive_seeds_min']:status='pass'
    else:status='not established'
    return dict(status=status,paired=trace,seed=per_seed,ci=ci,positive=direction,safety=safety,
       all_hard_clear=safe,claim='conditional on one recording',mean=np.mean([s['mean'] for s in per_seed]) if ci else None)
