"""Fit projected changes from each parent's own legal training histories before loss of ankle clearance."""
from stride_search import *
import reserve as reserve
from reserve_bridge import stable_sweep
from retention import choose_recovery
from multiprocessing.reduction import ForkingPickler

def collect_prefix(job):
    i,w,n=job
    r,x=stable_sweep((i,n,w,True))
    assert r['split']=='train' and r['hash']==arr(bank('train')['state'][i])
    # Every row precedes the transition, including the last legal action before an overrun.
    return r,x['obs'],np.asarray(x['qpos'])[:,[12,29]]
def features_at(w,X):
    h=np.tanh(np.tanh(X@w[0].T+w[1])@w[2].T+w[3])
    return np.c_[h,np.ones(len(h))]
def hazard(q,cross,delay):
    assert q.ndim==2 and q.shape[1]==2 and np.isfinite(q).all()
    tail=q[-1:].copy()
    if cross:tail[0,tail[0].argmax()]=.349
    peak=np.maximum.reduce([np.vstack([q,np.repeat(tail,delay+1,axis=0)])[j:j+len(q)] for j in range(1,delay+1)])
    risk=np.clip((peak-.265)/(.349-.265),0.,1.)
    fast=np.clip((peak-q)/.18,0.,1.)
    recent=np.clip((q-.145)/.165,0.,1.)
    return np.stack([risk**2,risk*fast,risk*recent,fast*np.clip((peak-.235)/.11,0.,1.)**2],axis=-1)
def regress(w,data,delay,strength):
    xx=[];yy=[];events=[]
    for r,x,q in data:
        assert r['split']=='train' and len(x)==len(q)==r['steps']
        cross=r['clearance']< -1.e-8
        y=hazard(q,cross,delay)
        if cross:events.append(dict(i=r['i'],time=r['steps']/HZ,limb=int(q[-1].argmax()),last=q[-min(delay+1,len(q)):]))
        xx.append(x);yy.append(y)
    X=features_at(w,np.vstack(xx));Y=np.vstack(yy)
    assert len(X)>512
    out=[];stats=[]
    for j in range(2):
        a=1+strength*Y[:,j,0]**2
        normal=a[:,None]*X
        b=np.linalg.solve(X.T@normal+np.eye(X.shape[1])*(.00012*len(X)),normal.T@Y[:,j])
        prediction=X@b
        m=Y[:,j,0]>.75
        typical=Y[:,j,0]<.01
        stats.append(dict(rare=int(m.sum()),observed=float(prediction[m,0].mean()) if m.any() else None,retained=float(np.mean(prediction[typical,0]**2)**.5) if typical.any() else None))
        out.append(b)
    return np.stack(out,1),dict(crossings=events,coverage=stats,frames=len(X))
def project_risk(w,beta,params):
    assert params.shape==(4,4) and np.isfinite(params).all()
    # Columns correspond to plantar flexors, dorsiflexors, toe flexors and knee/hip coupling.
    gain=np.array([[.6,1.3,0.,0.,0.,0.,0.],[0.,0.,-2.,-1.2,0.,0.,0.],[0.,0.,0.,0.,1.,0.,0.],[0.,0.,0.,0.,0.,.45,-.32]])
    return project(w,beta,params@gain,[10,11,12,4,5,2,9])
def rating(episodes):
    # Reaching a fall earlier is never rewarded. Short-horizon survivors still face the 10 second regression.
    def loss(r):
        if not r['ok']:return 12.+9.*(1-r['steps']/r['limit'])+3.*int(r['clearance']< -1.e-8)
        return min(5.,reserve.penalty(r))+.9*max(0.,1-r['clearance']/.024)
    costs=[loss(r) for r in episodes]
    return float(np.mean(costs[:12])+.68*np.mean(costs[12:]))
def strategy(w,resource,seed,j):
    rng=np.random.default_rng(seed)
    return dict(seed=seed,mode='bare',split='train',trainable='human',workers=8,method='prelimit forecast',source=sha('src/precursor.py'),parent=sha(w),
        hard=resource['hard'],normal=[int(i) for i in rng.permutation(resource['normal'])],lookahead=[4,6,3,5][j%4],priority=[19.,46.,90.,32.][(j//2)%4],
        epochs=8+2*(j%3),population=24,sigma=[.45,.75,.3,.55][j%4],prefix=190)
def search(folder,path,c):
    check()
    assert c['mode']=='bare' and c['split']=='train' and c['trainable']=='human' and H=='A' and c['source']==sha('src/precursor.py') and c['parent']==sha(path)
    assert c['method']=='prelimit forecast' and c['workers']==8 and c['population']==24
    first=read(Q/'first.json');hard=c['hard'];regular=c['normal'][:-10];eval_ids=hard+c['normal'][-10:]
    assert sorted(hard+c['normal'])==sorted(first['legal']) and hard==first['hard'] and len(hard)==12 and not set(regular)&set(eval_ids)
    start=time.time();u=measure()[0];out=folder/'search';out.mkdir(exist_ok=True)
    if (out/'summary.json').exists():
        r=read(out/'summary.json');assert r['spec']==c and r['proposal']==sha(out/'initial.npz');return
    w=weights(path);rng=np.random.default_rng(c['seed']);sub=ticks=0;hist=[]
    def account(records):
        nonlocal sub,ticks
        sub+=sum(t['nsub'] for t in records);ticks+=sum(t['steps'] for t in records)
    def update(idx):
        put(LOG/'stride.json',dict(name=folder.name,epoch=idx,epochs=c['epochs']+1,ticks=ticks,physical=sub,updated=time.time()))
    with concurrent.futures.ProcessPoolExecutor(8,mp_context=multiprocessing.get_context('fork'),initializer=init_worker) as pool:
        data=list(pool.map(collect_prefix,[(i,w,c['prefix']) for i in hard+regular[:36]]))
        account([x[0] for x in data])
        beta,fit=regress(w,data,c['lookahead'],c['priority'])
        compressed(out/'projection.npz',beta=beta);put(out/'fit.json',fit)
        def net(z):return project_risk(w,beta,z)
        center=np.zeros((4,4));center[0]=[.65,.86,.24,0.]
        sigma=np.full_like(center,c['sigma']);top=[np.zeros_like(center)]
        for it in range(c['epochs']):
            check()
            ids=hard+[int(k) for k in rng.choice(regular,4,replace=False)]
            noise=rng.standard_normal((12,4,4))
            params=np.clip(center+np.concatenate([noise,-noise])*sigma,-2.75,2.75)
            params[0]=0;params[1]=center;params[2]=top[-1] if it else 2*center
            n=[75,100,150][min(2,3*it//c['epochs'])]
            block=out/f'epoch-{it:02}.json';zpath=block.with_suffix('.npz')
            if block.exists() and zpath.exists():
                with np.load(zpath) as a:
                    np.testing.assert_array_equal(params,a['params']);np.testing.assert_array_equal(ids,a['ids'])
                    assert np.array_equal(beta,a['beta'])
                rows=read(block)
            else:
                rows=list(pool.map(reserve.early,[(i,net(z),n) for z in params for i in ids]))
                compressed(zpath,params=params,beta=beta,ids=ids);put(block,rows)
            assert all(r['split']=='train' and r['i']==ids[k%16] and r['limit']==n for k,r in enumerate(rows))
            account(rows)
            losses=np.array([rating(rows[j*16:j*16+16])+.025*(z*z).mean() for j,z in enumerate(params)])
            elite=params[np.argsort(losses)[:5]]
            center=.16*center+.84*elite.mean(0);sigma=np.maximum(.055,.27*sigma+.73*elite.std(0))
            top.append(elite[0]);hist.append(dict(horizon=n,baseline=losses[0],loss=losses.min(),winner=int(losses.argmin())))
            update(it+1)
        choices=[top[0]]
        for z in [center]+top[::-1]:
            if len(choices)>=8:break
            if not any(np.array_equal(z,k) for k in choices):choices.append(z)
        compressed(out/'finalists.npz',parameters=choices)
        runs=list(pool.map(stable_sweep,[(i,500,net(z),False) for z in choices for i in eval_ids]))
        account(runs);valid=[]
        for j,z in enumerate(choices):
            test=runs[j*22:(j+1)*22]
            a=reserve.summarize(test[:12]);b=reserve.summarize(test[12:])
            valid.append(dict(hard=a,ordinary=b,retention=credible(test[12:]),loss=rating(test),all=test))
        idx=choose_recovery(valid)
        winner=net(choices[idx])
        compressed(out/'initial.npz',**{f'p{j}':x for j,x in enumerate(winner)})
        proof=list(pool.map(stable_sweep,[(i,500,winner,str(out/'verified'/f'{i:02}.npz')) for i in eval_ids]))
        account(proof)
        for x,y in zip(proof,valid[idx]['all'],strict=True):
            assert all(x[k]==y[k] for k in ['speed','clearance','i','nsub','ok','drift'])
        update(c['epochs']+1)
    put(out/'summary.json',dict(spec=c,parent=sha(path),proposal=sha(out/'initial.npz'),fit=fit,checked=eval_ids,validation=valid,epochs=hist,selected=idx,
        physical_steps=sub,control_steps=ticks,cpu_s=measure()[0]-u,wall=time.time()-start,code=c['source'],ppo=False,proof=proof))
def anchors(folder):
    root=folder/'search'
    summary=read(root/'summary.json')
    rows=[];actions=[];importance=[];coverage=[]
    for k,v in enumerate(summary['proof']):
        if not v['ok'] or v['fall'] or v['clearance']< -1.e-8 or v['steps']!=500:continue
        i=v['i'];p=root/'verified'/f'{i:02}.npz'
        assert v['split']=='train' and sha(p)==v['archive'] and v['hash']==arr(bank('train')['state'][i])
        with np.load(p) as z:
            ids=np.arange(115) if k<12 else np.arange(0,500,5)
            q=z['qpos'][ids][:,[12,29]]
            near=np.max(hazard(q,False,4)[:,:,0],axis=1) if k<12 else np.zeros(len(ids))
            rows.append(z['obs'][ids]);actions.append(z['action'][ids])
            importance.extend((1.+4.*near)*(2. if k<12 else 1.))
            coverage.append(dict(i=i,frames=len(ids),difficult=k<12))
    if not coverage:return None
    return np.vstack(rows).astype('f'),np.vstack(actions).astype('f'),np.asarray(importance,'f'),coverage
