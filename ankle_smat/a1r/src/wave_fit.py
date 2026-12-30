"""Fit signed errors over a full stride in a training-only trust region. Keep true reevaluation separate."""
import tempo
from tempo import *
from load_response import _original_sweep
from types import SimpleNamespace
from adapt import init_lane
def packet(job):
    i,n,w=job
    e=sim();restore(e,i);obj=SimpleNamespace(e=e);init_lane(obj)
    row,x=_original_sweep((i,n,w,True))
    assert row['split']=='train' and row['hash']==arr(bank('train')['state'][i])
    if not row['ok']:return row,None
    q=np.asarray(x['qpos'])[:,[6,11,12,23,28,29]].reshape(-1,2,3)
    a=features(np.degrees(q)*[1.,-1.,1.],x['force'],np.asarray(x['heel']),obj.leg,e.mg/9.81,(2. if n>=500 else 1.,e.d.time))
    ref=desired()
    assert a is not None
    dc=(a['curves']-ref['curves'])/np.array(P['tol'][:4])[None,:,None]
    ds=(a['scalars']-ref['scalars'])/np.array(P['tol'][4:])
    np.testing.assert_allclose(np.c_[np.sqrt(np.mean(dc*dc,-1)),abs(ds)],np.asarray(row['side'])/P['tol'],rtol=2.e-9,atol=1.e-10)
    return row,np.concatenate([dc.flatten(),ds.flatten(),[(row['speed']-.9)/.09,row['drift']/.42]])
def residual(data,coeff):
    data=np.asarray(data)
    c=data[...,:808].reshape(*data.shape[:-1],2,4,101)
    s=data[...,808:814].reshape(*data.shape[:-1],2,3)
    w=np.array(coeff)
    dw=np.broadcast_to(w[:4,None],(4,101)).copy()
    dw[1,:47]*=1.65
    dw[3,:13]*=1.45
    # Each leg has independent signed errors. No temporal shift or best-side selection.
    y=c*np.sqrt(dw/202.)
    t=s*np.sqrt(.5*w[4:])
    return np.concatenate([y.reshape(data.shape[:-1]+(808,)),t.reshape(data.shape[:-1]+(6,)),data[...,814:]*[1.,.48]],-1)
def inverse_fit(z,y,ridge,radius):
    """An ensemble approximation to a damped least-squares step using the data-space Gram matrix."""
    assert z.ndim==2 and y.ndim==2 and len(z)==len(y) and np.isfinite(y).all()
    K=len(z)
    if K<4:return np.zeros(z.shape[1]),0.
    u=z-z.mean(0);v=y-y.mean(0)
    M=v@v.T
    reg=max(float(np.trace(M)/K)*ridge,1.e-6)
    weights=np.linalg.solve(M+reg*np.eye(K),v@y[0])
    delta=-weights@u
    norm=np.linalg.norm(delta)
    factor=min(1.,radius/max(1.e-12,norm))
    predicted=np.linalg.norm(y[0])-np.linalg.norm(y[0]-factor*weights@v)
    assert np.isfinite(predicted)
    return delta*factor,float(predicted)
def cost(r,v,coeff):
    if not r['ok']:
        return 28.+8.*(r['clearance']< -1.e-8)+12.*(1.-r['steps']/r['limit'])
    ratio=np.minimum(9.,np.asarray(r['err'])/P['tol'])
    h=np.linalg.norm(residual(v,coeff))
    terms=.63*h+.37*np.linalg.norm(np.sqrt(coeff)*ratio)
    # Treat cadence, support asymmetry and large lateral drift as independent regression tests.
    return float(terms+.25*max(0,ratio[4]-1.)+.25*max(0,ratio[6]-1.)+.15*max(0,ratio[5]-1.)+
        1.8*r['repeated']+21.*max(0.,abs(r['speed']-.9)-.065)+.6*abs(r['drift'])+22*max(0.,.025-r['clearance']))
def proposal_config(path,v,j,seed):
    q=tempo.specification(path,v,j,seed)
    cfg=[[.12,1.25,.18,1.25,.46,.32,.32],[.15,2.2,.12,.84,1.15,.5,.45],[.1,.9,.22,1.6,1.,.5,.65]][j%3]
    q.update(source=sha('src/wave_fit.py'),method='signed waveform least squares',weights=cfg,epochs=10+2*(j%3),population=24,
        horizon=[250,280,320][j%3],replicas=3,scale=[.15,.23,.105,.17,.27][j%5],damping=[.13,.42,.8,.26][(j//2)%4])
    return q
def score_rows(data,weights):
    return float(np.mean([cost(x,y,weights) for x,y in data]))
def assess(group,w):
    a=group[:8];b=group[8:]
    rows=[r for r,v in group]
    return dict(safe=credible(rows[:8]),recovery=credible(rows[8:]),hard=sum(r['clearance']< -1.e-8 for r in rows),
        loss=score_rows(a,w)+.13*score_rows(b,w),all=rows)
def one_step(params,simulations,c):
    m,n=c['population'],c['replicas'];g=c['weights']
    assert len(simulations)==m*n
    per=np.array([[cost(*pair,g) for pair in simulations[t*n:(t+1)*n]] for t in range(m)])
    loss=.85*per.mean(1)+.15*np.max(per,1)+.025*np.mean(params**2,1)
    ranking=np.argsort(loss);best=ranking[0]
    # Only compare like-for-like completed cycles for fitting. Failed trials retain their full cost above.
    proposals=[];improve=[];num=[]
    for j in range(n):
        use=[k for k in ranking if simulations[k*n+j][0]['ok']]
        if len(use)<4 or best not in use:continue
        assert use[0]==best
        z=params[use]
        r=residual(np.stack([simulations[k*n+j][1] for k in use]),g)
        delta,gain=inverse_fit(z,r,c['damping'],max(.26,c['scale']*np.sqrt(z.shape[1])))
        proposals.append(delta);improve.append(gain);num.append(len(z))
    direction=np.mean(proposals,axis=0) if proposals else np.zeros_like(params[0])
    return loss,best,direction,dict(counts=num,predicted=improve,norm=np.linalg.norm(direction))
def search(folder,path,c):
    check()
    assert H=='B' and c['method']=='signed waveform least squares' and c['source']==sha('src/wave_fit.py') and c['parent']==sha(path)
    assert c['split']=='train' and c['mode']=='bare' and c['trainable']=='human' and c['workers']==8
    legal=read(Q/'first.json')
    assert sorted(c['hard'])==sorted(legal['hard']) and sorted(c['normal']+c['hard'])==sorted(legal['legal'])
    dest=folder/'search';dest.mkdir(exist_ok=True)
    if (dest/'summary.json').exists():
        t=read(dest/'summary.json');assert c==t['spec'] and sha(dest/'initial.npz')==t['proposal'];return
    checks=c['normal'][-8:]+c['hard'][:4]
    cases=c['normal'][:-8]
    assert not set(checks)&set(cases)
    clock=time.time();cpu0=measure()[0]
    seed=c['seed'];w=weights(path);rng=np.random.default_rng(seed)
    k=c['knots'];groups=c['groups'];count=k*len(groups);m=c['population'];n=c['replicas']
    sub=ticks=0
    def countall(runs):
        nonlocal sub,ticks
        sub+=sum(r['nsub'] for r,x in runs);ticks+=sum(r['steps'] for r,x in runs)
    def progress(t):
        put(LOG/'stride.json',dict(name=folder.name,epoch=t,epochs=c['epochs'],ticks=ticks,physical=sub,updated=time.time()))
    hist=[];elites=[]
    with concurrent.futures.ProcessPoolExecutor(8,mp_context=multiprocessing.get_context('fork'),initializer=init_worker) as ex:
        first=list(ex.map(_original_sweep,[(i,340,w,True) for i in cases[:12]]))
        countall(first);valid=[z for r,z in first if r['ok']]
        if not valid:raise ArithmeticError('no stable gait training sequences')
        beta,fit=tempo.response_direction(w,k,valid)
        compressed(dest/'basis.npz',beta=beta)
        def net(z):return tempo.policy(w,beta,z,groups)
        center=np.zeros(count);last=center.copy();direction=last.copy()
        for it in range(c['epochs']):
            check()
            ids=[int(i) for i in rng.choice(cases,n,replace=False)]
            scale=c['scale']*(.32+.68*(1-it/c['epochs']))
            noise=rng.standard_normal((m//2,count))*scale
            params=center+np.vstack([noise,-noise])
            params[0]=0;params[1]=last;params[2]=center
            if it:
                for idx,alpha in enumerate([.35,.7,1.,1.5],3):params[idx]=last+alpha*direction
                params[7]=center+direction
            params=np.clip(params,-2.,2.)
            log=dest/f'rows-{it:02}.json';board=log.with_suffix('.npz')
            if log.exists() and board.exists():
                with np.load(board) as z:
                    np.testing.assert_array_equal(z['params'],params);np.testing.assert_array_equal(z['ids'],ids);np.testing.assert_array_equal(z['beta'],beta)
                    raw=z['vectors']
                rows=read(log)
                runs=[(r,y if r['ok'] else None) for r,y in zip(rows,raw,strict=True)]
            else:
                jobs=[(i,c['horizon'],net(z)) for z in params for i in ids]
                runs=list(ex.map(packet,jobs))
                compressed(board,params=params,beta=beta,ids=ids,vectors=[y if y is not None else np.zeros(816) for r,y in runs])
                put(log,[r for r,y in runs])
            countall(runs)
            loss,best,direction,diag=one_step(params,runs,c)
            elite=params[np.argsort(loss)[:4]]
            last=elite[0].copy();elites.append(last)
            center=np.clip(.48*last+.52*elite.mean(0)+.55*direction,-2.,2.)
            hist.append(dict(ids=ids,baseline=loss[0],retained=loss[1],best=loss[best],winner=int(best),least_squares=diag))
            progress(it+1)
        opts=[np.zeros(count)]
        for z in [center]+elites[::-1]:
            if len(opts)>=8:break
            if not any(np.array_equal(z,x) for x in opts):opts.append(z)
        compressed(dest/'finalists.npz',params=opts)
        trials=list(ex.map(packet,[(i,500,net(z)) for z in opts for i in checks]));countall(trials)
        valid=[assess(trials[j*12:j*12+12],c['weights']) for j in range(len(opts))]
        choice=tempo.safe_pick(valid);winner=net(opts[choice])
        compressed(dest/'initial.npz',**{f'p{j}':a for j,a in enumerate(winner)})
        verified=list(ex.map(_original_sweep,[(i,500,winner,str(dest/'heldout'/f'{i:02}.npz')) for i in checks]))
        countall([(r,None) for r in verified])
        for x,y in zip(verified,valid[choice]['all'],strict=True):
            assert all(x[k]==y[k] for k in ('i','clearance','drift','nsub','speed','ok'))
    put(dest/'summary.json',dict(parent=c['parent'],spec=c,proposal=sha(dest/'initial.npz'),checked=checks,validation=valid,epochs=hist,
        selected=choice,physical_steps=sub,control_steps=ticks,cpu_s=measure()[0]-cpu0,wall=time.time()-clock,stats=fit,code=c['source'],ppo=False))
