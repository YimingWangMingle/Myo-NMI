"""Symmetric experiments on training starts. Solve a constrained local model before testing a policy."""
from host_gate import require_worker
require_worker()
from deep_basis import *
from tasks import check
def design(rng,j,sd):
    # Couple a change near loading to a simultaneous change of the other leg at late support.
    a=rng.normal(0.,sd,(12,STEPS,13))
    for k in range(12):
        if k<8:
            left=(j+k)%STEPS
            a[k,[(left+p)%STEPS for p in [2,3,6,7]]]=0.
            if k<4:a[k]*=1.55
        else:a[k]*=[1.25,.68,.48,1.][k-8]
    # Signed, anatomically matched perturbations. Do not impose any action during a rollout.
    for k in range(4):
        p=(j+k)%4
        u=(p+4)%8
        a[k,p,[2,3,7,8,9]]+=np.array([.65,1.1,1.3,-2.68,-1.95])*sd
        a[k,u,[2,3,7,8,9,10,11,12]]+=np.array([-1.,-.76,-.44,.38,.51,1.82,1.44,-1.9])*sd
    return a.reshape(12,-1)
def good(r):
    return r['ok'] and .81<=r['speed']<=.99 and abs(r['drift'])<.2+.014*r['steps']/HZ and r['repeated']==0
def penalty(r,y,c):
    if not r['ok']:return 165.+42.*(1.-r['steps']/r['limit'])+17.*(r['clearance']<-1.e-8)
    assert y is not None and r['split']=='train'
    v=np.array(r['side'])/P['tol']
    a=.6*v.max(0)+.4*v.mean(0)
    norm=np.minimum(a,12.)-.6*np.minimum(a,1.)
    f=y[:808].reshape(2,4,101)
    knee=np.sqrt(np.mean(f[:,1,7:47]**2,1)).max()
    strike=np.sqrt(np.mean(f[:,3,np.r_[0:6,98:101]]**2,1)).max()
    support=np.sqrt(np.mean(f[:,3,49:61]**2,1)).max()
    toe=r.get('release') or {}
    steady=.8*toe.get('toe_risk',3.)+toe.get('scrape',3.)*.55+7.*min(4,r['repeated'])
    ds=abs(r['speed']-.9);dt=abs(r['drift'])
    risk=15.*ds+125.*max(0.,ds-.056)+2.5*dt+8.*max(0.,dt-.115-.012*r['steps']/HZ)
    return float(min(145.,norm@c['weights']+.99*knee+.19*strike+.34*support+steady+risk+42.*max(0.,.026-r['clearance'])))
def grade(rows,c):
    v=np.array([penalty(r,y,c) for r,y in rows])
    return float(.76*v.mean()+.24*v.max())
def profile(rows):
    use=[r for r,y in rows if r['ok']]
    valid=len(use);ok=sum(good(r) for r in use)
    result=dict(n=len(rows),valid=valid,safe=ok,hard=sum(r['clearance']<-1e-8 for r,y in rows))
    if valid:
        result.update(median=np.median([r['err'] for r in use],0),velocity=np.mean([r['speed'] for r in use]),drift=np.mean([r['drift'] for r in use]))
    return result
def signals(group):
    # Differentiate mean speed and lateral travel. Per-start deviations enter the residual separately.
    return np.mean([[(r['speed']-.9)/.04,r['drift']/(.12+.01*r['steps']/HZ)] for r,y in group],0)
def transfer(Y,w):
    f=Y[...,:808].reshape(*Y.shape[:-1],2,4,101)
    s=Y[...,808:814].reshape(*Y.shape[:-1],2,3)
    # Robust normalized losses, scaled by reference tolerances before fitting this local model.
    amp=np.sqrt(np.mean(f[0]**2,-1))
    weight=np.broadcast_to(np.array(w[:4])[None,None,:,None],(*amp.shape,101)).copy()
    weight[:,:,1,8:45]*=1.78
    weight[:,:,3,49:62]*=1.44
    weight[:,:,3,0:4]*=1.16
    vf=f*np.sqrt(weight/(202*np.maximum(amp[...,None],.86)))
    vs=s*np.sqrt(.5*np.array(w[4:])/np.maximum(abs(s[0]),.9))
    motion=Y[...,814:]*[1.85,1.82]
    X=np.concatenate([vf.reshape(*Y.shape[:-1],808),vs.reshape(*Y.shape[:-1],6),motion],-1)
    return X.reshape(len(X),-1)/np.sqrt(Y.shape[1])
def tangent(gram,rhs,gradient,goal):
    # Two equality constraints in the estimated model, with a rank check before applying them.
    unconstrained=np.linalg.solve(gram,rhs)
    base=np.linalg.solve(gram,gradient)
    den=gradient.T@base
    pinv=np.linalg.pinv(den,rcond=.002,hermitian=True)
    return unconstrained,unconstrained+base@(pinv@(goal-gradient.T@unconstrained))
def propose(d,center,pairs,c):
    assert len(pairs)==24 and len(d)==12 and len({len(g) for g in pairs})==1
    ids=[i for i in range(12) if all(r['ok'] for r,y in pairs[i]+pairs[12+i])]
    record=dict(pairs=len(ids),fit=False)
    if len(ids)<4 or not all(r['ok'] for r,y in center):return None,record
    groups=[center]+[pairs[i] for i in ids]+[pairs[i+12] for i in ids]
    Y=np.array([[u for r,u in g] for g in groups])
    assert Y.ndim==3 and Y.shape[-1]==816
    B=np.array(list(map(signals,groups)))
    g=.5*(B[1:len(ids)+1]-B[1+len(ids):])
    goal=-.48*np.clip(B[0],[-1.4,-.68],[1.4,.68])
    record.update(fit=True,initial=B[0],requested=goal)
    updates=[]
    for k in (0,1):
        w=np.array(c['weights'])
        if k:w=w*[1.,2.6,1.,.43,1.37,1.,1.]
        bank_t=transfer(Y,w)
        a,b=np.split(bank_t[1:],2)
        f=bank_t[0]
        deriv=.5*(a-b);curve=.5*(a+b)-f
        damp=.58*np.sum(curve**2,1)+.052*np.sum(deriv**2,1)+.003
        M=deriv@deriv.T+np.diag(damp)
        free,bound=tangent(M,-deriv@f,g,goal)
        same=tangent(M,-deriv@f,g,np.zeros(2))[1]
        if not k:
            record.update(free=g.T@free,projected=g.T@bound,fixed=g.T@same)
        for coeff in (free,bound,same):
            delta=coeff@d[ids];updates.append(delta*min(1.,1.34/(1.e-7+np.linalg.norm(delta))))
    assert np.isfinite(updates).all()
    return np.array(updates),record
def trial_step(take,state,c,rng,k,metric):
    scale=state['scale'];actor=state['actor'];base=state['base'];prev=state['path']
    d=design(rng,k,scale)
    up=cf.restrict(np.clip(actor+np.vstack([d,-d]),-2.8,2.8),metric,c['radius'])
    pairs=take('paired',up)
    delta,r=propose((up[:12]-up[12:])*.5,base,pairs,c)
    loss=np.array([grade(q,c) for q in pairs]);idx=loss.argmin()
    if delta is None:
        plus=up[idx]-actor
        steps=.54*plus+rng.normal(0.,scale*.55,(8,NCOEF))
    else:
        free,fix,same,alt,altfix,altsame=delta
        steps=np.stack([free,fix,same,1.9*fix,.52*fix,altfix,altsame,.68*(fix+altfix)+.51*prev])
    extra=cf.restrict(np.clip(actor+steps,-2.8,2.8),metric,c['radius'])
    fresh=take('test',extra)
    group=pairs+fresh
    cost=np.r_[loss,[grade(q,c) for q in fresh]]
    loss0=grade(base,c)
    j=int(cost.argmin());keep=cost[j]<loss0-1.e-6
    selected=np.vstack([up,extra])[j] if keep else actor
    after=group[j] if keep else base
    nextstate=dict(actor=selected,path=.65*prev+.85*(selected-actor),base=after,scale=float(np.clip(scale*(1.12 if keep and j<24 else (.99 if keep else .83)),.009,.116)))
    r.update(index=j if keep else -1,loss=grade(after,c),first=loss0,costs=cost,scale=scale,summary=profile(after))
    assert r['loss']<=loss0 and (delta is None)==(not r['fit'])
    return nextstate,r
def pilot(tag,j):
    assert require_worker() in ('A','B')
    path=Path('servers',tag[6],'output/candidates',tag,'latest.npz');w=weights(path);c=spec(j);v=read('queue/stride.json')
    c.update(weights=[.2,5.,.27,3.21,1.76,1.05,.76],scale=.063,frames=292,radius=.215,seed=726971+j)
    dst=Path('logs','tangent-'+tag)
    dst.mkdir(parents=True,exist_ok=True);rng=np.random.default_rng(c['seed'])
    if (dst/'summary.json').exists():return
    ids=v['normal'];used=ids[:12];held=ids[12:22]
    start=time.time();hist=[];evaluated=[]
    with concurrent.futures.ProcessPoolExecutor(5,mp_context=multiprocessing.get_context('fork'),initializer=init_worker) as pool:
        samples=list(pool.map(serialize_sweep,[(i,378,w,True) for i in used]))
        basis,fit,x=inverse_basis(w,c,[z for r,z in samples if r['ok']])
        M=action_metric(w,basis,x);ns=sum(r['nsub'] for r,z in samples)
        zero=np.zeros(NCOEF)
        feasible=[r['i'] for r,z in samples if r['ok'] and not r['repeated']]
        assert len(feasible)>=2
        def run(title,params,trials,n):
            nonlocal ns
            check()
            assert set(trials)<=set(ids)
            jobs=[(i,n,project(w,basis,a)) for a in params for i in trials]
            out=list(pool.map(checked_packet,jobs))
            assert all(r['split']=='train' for r,y in out)
            ns+=sum(r['nsub'] for r,y in out)
            compressed(dst/(title+'.npz'),actors=params,wave=np.stack([y if y is not None else np.zeros(816) for r,y in out]))
            put(dst/(title+'.json'),[r for r,y in out])
            return [out[i:i+len(trials)] for i in range(0,len(out),len(trials))]
        trial=feasible[:2]
        center=run('entry',[zero],trial,c['frames'])[0]
        state=dict(actor=zero,scale=c['scale'],base=center,path=zero)
        print(tag,trial,'start',profile(center),flush=True)
        for k in range(18):
            if k and k%6==0:
                trial=rng.choice(feasible,size=2,replace=False).tolist()
                center,top=run(f'panel-{k}',[zero,state['actor']],trial,c['frames'])
                if grade(top,c)>grade(center,c)+1.5:state.update(actor=zero,path=zero,base=center)
                else:state.update(base=top)
            def take(label,params):return run(f'{label}-{k}',params,trial,c['frames'])
            state,r=trial_step(take,state,c,rng,k,M)
            hist.append(dict(r,ids=trial))
            print(k,r['pairs'],r['index'],round(r['first'],3),round(r['loss'],3),flush=True)
            if (k+1)%6==0:evaluated.append(state['actor'])
        group=run('validation',[zero]+evaluated,held,772)
        results=[profile(g) for g in group]
        for idx,row in enumerate(results):print(tag,idx,row,flush=True)
    put(dst/'summary.json',dict(platform=H,definition=sha('src/tangent_fit.py'),seed=sha(path),settings=c,fit=fit,split='train',train=used,held=held,tag=tag,
       steps=hist,results=results,physical=ns,ppo=False,wall=time.time()-start))
if __name__=='__main__':
    for i,n in enumerate(sys.argv[1:]):pilot(n,i)
