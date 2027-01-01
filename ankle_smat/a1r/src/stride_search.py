"""Improve a single human network by searching a low-rank subspace of its last affine layer.

The phase fit only builds offline search directions. Neither phase nor a reference enters the
actor. All optimization rollouts start in the training bank. Development is scored by block.py.
"""
from host_gate import require_worker
require_worker()
from landing import *
from gait import features,error
from adapt import init_lane
import functools
def basis_fit(w,X,Y,penalty):
    assert X.shape[1]==67 and Y.shape[0]==len(X) and len(X)>128
    h=np.tanh(np.tanh(X@w[0].T+w[1])@w[2].T+w[3])
    out=np.tanh(h@w[4].T+w[5])
    x=np.c_[h,np.ones(len(h))]
    beta=np.linalg.solve(x.T@x+penalty*np.eye(129),x.T@Y)
    return beta,np.mean((x@beta-Y)**2,axis=0),np.mean(np.abs(out)>.95,axis=0)
def directions(w,k,n):
    """Symmetric preactivation bases separated into terminal swing, load, stance and push-off."""
    x=[];y=[]
    for seq in n:
        a=seq['obs'];f=seq['force'];marks=events(f)[1]
        for j in (0,1):
            ids=np.flatnonzero(marks[:,j])
            for u,v in zip(ids[:-1],ids[1:]):
                if not 34<=v-u<=84:continue
                p=(np.arange(v-u)/(v-u))[:,None]
                centers=(np.arange(k)/k)[None,:]
                vals=np.exp(-.5*((np.mod(p-centers+.5,1)-.5)*k/.63)**2)
                vals/=vals.sum(1,keepdims=True)
                b=np.zeros((v-u,2,k));b[:,j]=vals
                x.extend(a[u:v]);y.extend(b.reshape(v-u,2*k))
    # Same state can appear twice, so undo the side attenuation after least squares.
    m,loss,sat=basis_fit(w,np.asarray(x,'f'),2*np.asarray(y),len(x)*.00045)
    assert np.isfinite(m).all()
    return m.reshape(129,2,k),dict(observations=len(x),phase_rmse=np.sqrt(loss),saturation=sat)
def project(w,direction,z,muscles):
    assert z.shape==(direction.shape[-1],len(muscles)) and np.isfinite(z).all()
    change=np.zeros((26,129))
    for j in range(2):change[13*j+np.array(muscles)]=(direction[:,j]@z).T
    return (*w[:4],(w[4]+change[:,:128]).astype('f'),(w[5]+change[:,128]).astype('f'))
def sweep(job):
    i,limit,w,record=job
    e=sim();restore(e,i);d=e.d;m=e.m
    assert e.bank is bank('train') and e.suit is None and clear(d.qpos)>=-1e-8
    leg=SimpleNamespace(e=e);init_lane(leg)
    f=load()[1].actor
    gap=clear(d.qpos);act=[];forces=[];angles=[];heels=[];vel=[];obs0=[];xy=[];trajectory=[]
    for it in range(limit):
        ob=obs(e);a=f(w,ob)
        if record:obs0.append(ob);act.append(a);trajectory.append(d.qpos.copy())
        forces.append(vertical(m,d,leg.feet));angles.append(d.qpos[[6,11,12,23,28,29]])
        heels.append(d.site_xpos[leg.heels].copy());vel.append(d.qvel[e.x]);xy.append([d.qpos[e.x],e.prev_y])
        checked_step(e,a);gap=min(gap,e.min_gap)
        if e.fell or gap< -1.e-8:break
    speed=(d.qpos[e.x]-e.x0)/d.time;dr=e.prev_y-e.y0
    f=np.array(forces)
    start=1.0 if limit<500 else 2.
    gait=features(np.degrees(np.array(angles).reshape(-1,2,3))*[1,-1,1],f,np.array(heels),leg.leg,e.mg/9.81,(start,d.time)) if e.tick==limit else None
    side,worst=error(gait,desired()) if gait is not None else (None,None)
    ids=np.argwhere(events(f)[1][int(HZ*start):]);repeat=int(np.sum(np.diff(ids[:,1])==0))
    use=bool(gait is not None and not e.fell and gap>=-1.e-8)
    result=dict(i=i,speed=speed,drift=dr,clearance=gap,fall=e.fell,steps=e.tick,nsub=round(d.time/DT),repeated=repeat,ok=use,
          err=worst,side=side,split='train',hash=arr(e.bank['state'][i]),limit=limit)
    if record:
        data=dict(obs=np.asarray(obs0),force=f,action=np.asarray(act),qpos=trajectory,heel=heels)
        if isinstance(record,str):
            p=Path(record);compressed(p,**data);result.update(archive=sha(p),trace=arr(data['action']));put(p.with_suffix('.json'),result)
        else:return result,data
    return result
def metric(r,w):
    if not r['ok']:return 30.+40.*(1.-r['steps']/r['limit'])+10*int(r['clearance']< -1.e-8)
    avg=.45*np.mean(r['side'],axis=0)+.55*np.array(r['err'])
    cost=np.minimum(10,avg/P['tol'])@w
    return float(cost+1.8*r['repeated']+20*max(0.,abs(r['speed']-.9)-.05)+3*abs(r['speed']-.9)+.5*abs(r['drift'])+.6*abs(r['drift'])/max(.4,r['steps']/50)+28*max(0,.025-r['clearance']))
def quality(rows,w):
    a=[metric(r,w) for r in rows]
    return float(np.mean(a)+.1*np.max(a))
def credible(rows):
    return sum(r['ok'] and .74<=r['speed']<=1.08 and abs(r['drift'])<.65 and r['repeated']==0 for r in rows)
def init_worker():
    sim();load()
def optimize(folder,path,spec):
    check()
    assert spec['mode']=='bare' and spec['trainable']=='human' and spec['split']=='train' and spec['parent']==sha(path)
    dest=folder/'search';dest.mkdir(exist_ok=True,parents=True)
    if (dest/'summary.json').exists():
        old=read(dest/'summary.json')
        assert old['spec']==spec and sha(dest/'initial.npz')==old['proposal']
        return
    w=weights(path);rng=np.random.default_rng(spec['seed']);k=spec['knots'];mus=spec['muscles'];importance=np.array(spec['cost'])
    assert set(spec['normal']).isdisjoint(spec['hard']) and set(spec['normal']+spec['hard'])<=set(read(Q/'first.json')['legal'])
    checks=spec['normal'][-6:]+spec['hard'][-2:]
    cases=spec['normal'][:-6]
    assert set(checks).isdisjoint(cases)
    start=time.time();cpu0=measure()[0] if H in ('A','B') else 0;count=0;sub=0
    pop=spec['population'];stage=spec['epochs'];n=spec['replicas'];dim=k*len(mus)
    def update(rows):
        nonlocal count,sub
        count+=sum(x['steps'] for x in rows);sub+=sum(x['nsub'] for x in rows)
    def save_progress(it):
        put(LOG/'stride.json',dict(name=folder.name,epoch=it,epochs=stage,ticks=count,physical=sub,updated=time.time()))
    with concurrent.futures.ProcessPoolExecutor(spec['workers'],mp_context=multiprocessing.get_context('fork'),initializer=init_worker) as p:
        base=list(p.map(sweep,[(i,300,w,True) for i in cases[:8]]))
        update([a for a,b in base])
        seq=[b for a,b in base if a['ok']]
        if not seq:raise ArithmeticError('parent has no clean training cycles')
        direction,stats=directions(w,k,seq)
        compressed(dest/'directions.npz',basis=direction)
        center=np.zeros((k,len(mus)));sigma=np.full_like(center,spec['scale'])
        hall=[];epochs=[]
        def network(z):return project(w,direction,z,mus)
        for it in range(stage):
            check();pool=rng.choice(cases,n,replace=False)
            noise=rng.standard_normal((pop//2,k,len(mus)))
            z=np.clip(center+np.r_[noise,-noise]*sigma,-1.6,1.6)
            z[0]=0.;z[1]=center
            if it:z[2]=hall[-1]
            allruns=list(p.map(sweep,[(int(i),spec['horizon'],network(a),False) for a in z for i in pool]))
            update(allruns)
            score=np.array([quality(allruns[q*n:q*n+n],importance)+.11*np.mean(z[q]**2) for q in range(pop)])
            rank=np.argsort(score);best=rank[0]
            elite=z[rank[:max(4,pop//5)]]
            hall.append(z[best].copy())
            center=.18*center+.82*elite.mean(0)
            sigma=np.clip(.3*sigma+.7*elite.std(0),.07*spec['scale'],spec['scale']*1.2)
            compressed(dest/f'population-{it:03}.npz',weights=z,score=score,sigma=sigma,indices=pool)
            put(dest/f'rollouts-{it:03}.json',allruns)
            epochs.append(dict(base=score[0],best=score[best],clean=sum(r['ok'] for r in allruns),winner=int(best),observed=len(allruns)))
            save_progress(it+1)
        check()
        finalists=[np.zeros_like(center),center]+[a for a in hall if a.any()][-6:]
        full=list(p.map(sweep,[(i,500,network(a),False) for a in finalists for i in checks]))
        update(full)
        scores=[]
        for j,q in enumerate(finalists):
            records=full[j*len(checks):(j+1)*len(checks)]
            regular=records[:-2];hard=records[-2:]
            scores.append(dict(loss=quality(regular,importance)+.08*quality(hard,importance),safe=credible(regular),recovery=credible(hard),all=records))
        eligible=[j for j,r in enumerate(scores) if r['safe']>=scores[0]['safe'] and r['recovery']>=scores[0]['recovery']]
        idx=min(eligible,key=lambda j:scores[j]['loss'])
        winner=network(finalists[idx])
        compressed(dest/'initial.npz',**{f'p{a}':v for a,v in enumerate(winner)})
        compressed(dest/'finalists.npz',residual=finalists)
        pfx=dest/'heldout'
        examples=list(p.map(sweep,[(i,500,winner,str(pfx/f'{i:02}.npz')) for i in checks]))
        update(examples)
        for x,y in zip(examples,scores[idx]['all'],strict=True):
            assert x['steps']==y['steps'] and x['speed']==y['speed'] and x['clearance']==y['clearance']
            if x['ok']:np.testing.assert_array_equal(x['err'],y['err'])
    cpu1=measure()[0] if H in ('A','B') else 0
    put(dest/'summary.json',dict(spec=spec,parent=sha(path),proposal=sha(dest/'initial.npz'),stats=stats,epochs=epochs,checked=checks,
      validation=scores,selected=idx,control_steps=count,physical_steps=sub,cpu_s=cpu1-cpu0,wall=time.time()-start,code=sha('src/stride_search.py'),ppo=False))
def plan(seed,prior,normal,hard,variant,scale=.24):
    rng=np.random.default_rng(seed)
    def shuffled(seq):return [int(x) for x in rng.permutation(seq)]
    mode=variant%4
    strength=[[.08,.35,.13,1.1,.22,.19,.14],[.12,.8,.15,.8,.12,.22,.14],[.13,.25,.18,.85,.48,.48,.35],[.1,.38,.2,1.6,.1,.14,.12]][mode]
    muscle=[[2,3,6,7,8,9,10,11,12],[2,3,6,7,8,9],[0,1,2,3,6,7,9,10,11,12],list(range(13))][mode]
    return dict(mode='bare',trainable='human',split='train',parent=sha(prior),seed=seed,normal=shuffled(normal),hard=shuffled(hard),
        cost=strength,muscles=muscle,knots=[5,6,4,8][mode],scale=scale,population=32,epochs=10,replicas=3,horizon=250,workers=8)
