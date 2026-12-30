"""Recheck ankle candidates at smaller parameter steps with an ordinary-state retention metric."""
import reserve as rs
from reserve_bridge import stable_sweep
from stride_search import *
from multiprocessing.reduction import ForkingPickler
def attenuate(w,trace,zeta):
    # Penalize changes along hidden features occupied in ordinary walking.
    h=np.tanh(np.tanh(trace@w[0].T+w[1])@w[2].T+w[3]);m=np.c_[h,np.ones(len(h))]
    return np.linalg.solve(np.eye(m.shape[1])+zeta*(m.T@m)/len(m),np.eye(m.shape[1]))
def refit(w,coef,ids,alpha):
    X=[]
    for i in ids:
        p=OUT/'R1_audit'/f'{i:02}.npz'
        r=read(p.with_suffix('.json'));assert r['legal'] and r['split']=='train' and not r['fall'] and r['first_violation'] is None and r['archive']==sha(p)
        with np.load(p) as z:X.append(z['obs'][::3])
    small=attenuate(w,np.concatenate(X),alpha)
    return (small@coef.reshape(129,-1)).reshape(coef.shape)
def choose_recovery(rows):
    b=rows[0];eligible=[]
    for j,r in enumerate(rows):
        if r['ordinary']['hard']>b['ordinary']['hard'] or r['ordinary']['ok']<b['ordinary']['ok']:continue
        if r['retention']<b['retention'] or r['hard']['ok']<b['hard']['ok'] or r['hard']['hard']>b['hard']['hard']:continue
        eligible.append(j)
    return min(eligible,key=lambda j:(rows[j]['hard']['hard'], -rows[j]['hard']['ok'],rows[j]['loss']))
def reduce_candidates(results):
    # Filter exact duplicate winners before scheduling independent trials.
    out=[];seen=set()
    for k in sorted(range(1,len(results)),key=lambda j:(results[j]['hard']['hard'],-results[j]['hard']['ok'],results[j]['loss'])):
        digest=tuple((r['nsub'],r['speed'],r['drift']) for r in results[k]['all'])
        if digest not in seen:out.append(k);seen.add(digest)
        if len(out)==2:break
    return out
def shorten(folder,path,spec):
    check()
    assert spec['method']=='anticipatory ankle reserve' and spec['split']=='train' and H=='A'
    out=folder/'search';out.mkdir(exist_ok=True)
    if (out/'summary.json').exists():
        old=read(out/'summary.json');assert old['spec']==spec and old['proposal']==sha(out/'initial.npz');return
    src=folder/'coarse'
    rs.search(src,path,spec)
    original=src/'search';old=read(original/'summary.json');assert old['parent']==sha(path) and old['spec']==spec
    start=time.time();c0=measure()[0]
    w=weights(path);ids=spec['hard']+spec['normal'][-10:]
    assert ids==old['checked'] and len(ids)==22
    assert not set(spec['normal'][:-10])&set(ids)
    with np.load(original/'projection.npz') as z:beta=z['beta']
    with np.load(original/'finalists.npz') as z:steps=z['residual']
    narrowed=refit(w,beta,spec['normal'][:-10],spec['attenuation'])
    compressed(out/'projection.npz',original=beta,retained=narrowed)
    keep=reduce_candidates(old['validation'])
    tested=old['validation'].copy();choices=[(j,1.,False) for j in range(len(steps))]
    def apply(option):
        j,scale,shrink=option
        return rs.shift(w,narrowed if shrink else beta,scale*steps[j])
    trials=[(j,scale,narrow) for j in keep for scale,narrow in [(.15,False),(.35,False),(.6,False),(.82,False),(.6,True),(1.,True)]]
    sub=ticks=0
    with concurrent.futures.ProcessPoolExecutor(8,mp_context=multiprocessing.get_context('fork'),initializer=init_worker) as pool:
        for z,option in enumerate(trials):
            check();record=out/f'ordinary-{z:02}.json'
            if record.exists():
                cached=read(record);assert cached['option']==list(option)
                d=cached['rows']
            else:
                d=list(pool.map(stable_sweep,[(i,500,apply(option),False) for i in ids]))
                put(record,dict(option=option,rows=d))
            a=rs.summarize(d[:12]);b=rs.summarize(d[12:])
            ticks+=a['steps']+b['steps'];sub+=a['physical']+b['physical']
            tested.append(dict(hard=a,ordinary=b,all=d,loss=a['loss']+.68*b['loss'],retention=credible(d[12:])))
            choices.append(option)
            put(LOG/'stride.json',dict(name=folder.name,epoch=spec['epochs']+z+1,epochs=spec['epochs']+len(trials),ticks=old['control_steps']+ticks,physical=old['physical_steps']+sub,updated=time.time()))
        idx=choose_recovery(tested)
        winner=apply(choices[idx])
        compressed(out/'initial.npz',**{f'p{j}':x for j,x in enumerate(winner)})
        if idx!=old['selected']:
            proof=list(pool.map(stable_sweep,[(i,500,winner,str(out/'verified'/f'{i:02}.npz')) for i in ids]))
            for a,b in zip(proof,tested[idx]['all'],strict=True):
                assert all(a[k]==b[k] for k in ['speed','clearance','i','nsub','ok','drift'])
                sub+=a['nsub'];ticks+=a['steps']
        else:
            for a,b in zip(winner,weights(original/'initial.npz'),strict=True):np.testing.assert_array_equal(a,b)
    put(out/'summary.json',dict(spec=spec,parent=sha(path),proposal=sha(out/'initial.npz'),checked=ids,validation=tested,selected=idx,original=old['selected'],
        coarse=sha(original/'summary.json'),options=choices,physical_steps=old['physical_steps']+sub,control_steps=old['control_steps']+ticks,
        cpu_s=old['cpu_s']+measure()[0]-c0,wall=old['wall']+time.time()-start,code=sha('src/retention.py'),ppo=False))
