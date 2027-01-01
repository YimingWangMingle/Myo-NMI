"""Training experiment for several consecutive unassisted weight transfers. Not a development evaluator."""
from host_gate import require_worker
require_worker()
from paired_loading import *
from landing import snap
def ready(i,path):
    assert i in read('queue/stride.json')['normal']
    e=sim();restore(e,i);feet=foot_ids(e.m);net=load()[1].actor;w=align(weights(path));f=[]
    assert e.bank is bank('train') and e.suit is None and clear(e.d.qpos)>=-1.e-8
    at=side=period=None
    for k in range(240):
        f.append(vertical(e.m,e.d,feet))
        if k>=105 and at is None:
            hits=events(np.array(f))[1]
            for j in np.flatnonzero(hits[-1]):
                rows=np.flatnonzero(hits[:,j])
                if len(rows)<2:continue
                p=int(k-rows[-2])
                if 46<=p<=78:
                    period=p;side=int(j);at=k;break
        if at is not None and k-at>=round(.24*period):
            return dict(i=i,ready=True,source=sha(path),state=arr(e.bank['state'][i]),split='train',fragment=snap(e),side=side,
                        contact=at,period=period,tick=k,nsub=round(e.d.time/DT),clearance=clear(e.d.qpos))
        checked_step(e,net(w,obs(e)))
        if e.fell or e.min_gap< -1.e-8:break
    return dict(i=i,ready=False,split='train',nsub=round(e.d.time/DT))
def points(e,feet):
    d=e.d;angle=np.degrees(d.qpos[[6,11,12,23,28,29]].reshape(2,3))*[1.,-1.,1.]
    return np.r_[vertical(e.m,d,feet),angle.ravel(),d.qpos[0:6],d.qvel[0:3],e.vy]
@lru_cache(None)
def policy_seq(path):
    return align(weights(path)),sha(path)
def step_trial(job):
    d,path,u,extra,save=job
    assert d['ready'] and d['i'] in read('queue/stride.json')['normal'] and d['state']==arr(bank('train')['state'][d['i']]) and d['split']=='train'
    assert u.shape[1:]==(26,) and 0<len(u)<240 and np.isfinite(u).all() and np.max(abs(u))<=1.5
    w,h=policy_seq(path);assert h==d['source']
    e=sim();rewind(e,d['fragment']);assert e.tick==d['tick'] and not e.suit and not e.other_forces.any()
    feet=foot_ids(e.m);net=load()[1].actor;x=[];a=[];y=[];x0=e.d.qpos[e.x];y0=e.prev_y
    gap=d['clearance'];p=round(e.d.time/DT);assert p==24*e.tick
    for j in range(len(u)+extra):
        before=obs(e);pi=net(w,before)
        if j<len(u):pi=np.clip(pi+u[j].astype(pi.dtype),-1.,1.)
        x.append(points(e,feet))
        if save:y.append(before);a.append(pi)
        checked_step(e,pi);gap=min(gap,e.min_gap)
        if e.fell or gap< -1.e-8:break
    r=dict(nsub=round(e.d.time/DT)-p,ticks=e.tick-d['tick'],split='train',mode='bare',i=d['i'],at=d['tick'],size=len(u),BW_N=e.mg,
           gap=gap,fall=e.fell,v=(e.d.qpos[e.x]-x0)*HZ/len(x),drift=e.prev_y-y0,
           ok=not e.fell and gap>=-1.e-8 and len(x)==len(u)+extra)
    if save:
        f=Path(save);compressed(f,x=x,obs=y,action=a,delta=u)
        r.update(archive=sha(f),parent=h,trajectory=arr(np.array(x)))
        put(f.with_suffix('.json'),r)
    return r,np.array(x)
def represent(z,n):
    # Bilateral knots spaced by about 100 ms. No phase feature is added to the student.
    a=np.linspace(0,len(z),n,endpoint=False)
    b=np.vstack((z,np.zeros((1,26))))
    y=np.floor(a).astype(int);k=(a-y)[:,None]
    return np.clip(b[y]*(1.-k)+b[y+1]*k,-1.4,1.4).astype('f')
def fields(x,r):
    f=x[:,:2];touch,hits=events(f)
    g=lowpass(f,15)/r['BW_N'];q=lowpass(x[:,2:8],6).reshape(-1,2,3)
    return g,q,touch,hits
def check_events(x,r):
    if not r['ok']:return dict(valid=False)
    g,q,on,hits=fields(x,r)
    times,sides=np.nonzero(hits)
    ref=desired()['curves'];err=[];early=[]
    for j in range(2):
        ix=np.flatnonzero(hits[:,j])
        if len(ix)<2:continue
        for a,b in zip(ix[:-1],ix[1:]):
            ph=np.linspace(a,b,101);t=np.arange(len(g))
            dq=np.interp(ph,t,q[:,j,1])-ref[j,1]
            df=np.interp(ph,t,g[:,j])-ref[j,3]
            err.append([j,a,b,np.sqrt(np.mean(dq*dq)),np.sqrt(np.mean(df*df)),g[a,j],q[a+5,j,1],on[a:b,j].mean()])
            early.append(np.mean(g[a:a+3,j]))
    return dict(valid=bool(len(err)>=2 and not (np.diff(sides)==0).any()),cycles=err,time=times.tolist(),legs=sides.tolist(),speed=r['v'],drift=r['drift'],
           mean=np.mean(err,0)[3:].tolist() if err else None)
def compare_window(job):
    d,path,u,tempo=job
    r,x=step_trial((d,path,u,0,None))
    if not r['ok']:return r,None
    n=len(x);target=desired()['curves'];g,q,on,hits=fields(x,r)
    # Use only a past contact and the previous period to define an offline target for an entire bout.
    phase=(d['tick']-d['contact'])/d['period']+np.arange(n)/tempo
    phase=(phase[:,None]+np.array([d['side'],1-d['side']])[None,:]*.5)%1.
    ref=np.stack([np.column_stack([np.interp(phase[:,j]*100,np.arange(101),v) for v in target[j]]) for j in (0,1)],axis=1)
    # Distinct signed residuals for impulse, timeliness, knee yielding and trunk velocity.
    m=np.sqrt(n)
    dq=(q-ref[:,:,:3])/[34.,8.5,18.]
    df=(g-ref[:,:,3])/.207
    speed=(x[:,14]-.9)/.38
    pose=np.column_stack([(x[:,9]-.895)/.051,(x[:,10]-x[0,10])/.11,x[:,11]/.16,x[:,12]/.16,x[:,13]/.34,x[:,15]/.36,x[:,17]/.23])
    block=np.c_[df,dq.reshape(n,6),speed,.55*pose]
    start=np.flatnonzero(hits[:,0]|hits[:,1])
    sides=np.argmax(hits[start],1)
    alternation=np.count_nonzero(np.diff(sides)==0)
    extra=[(r['v']-.9)/.099,r['drift']/.082,max(0.,.024-r['gap'])/.018,2.75*alternation,
           (x[-9:,14].mean()-.9)/.28,x[-6:,17].mean()/.19,max(0.,.85-x[:,9].min())/.024]
    delta=np.r_[block.ravel()/m,extra,u.ravel()/(m*3.4)]
    r.update(cost=float(delta@delta),force=np.mean(df**2)**.5*.207,knee=np.mean(dq[:,:,1]**2)**.5*8.5,
       count=len(start),consecutive=int(alternation))
    return r,delta
def update(z0,delta,base,results,scale,moving):
    denom=np.maximum(1.,np.sqrt(np.mean(base*base)))
    n=len(delta)//2;flag=[j for j in range(n) if results[j][1] is not None and results[j+n][1] is not None]
    costs=np.array([r.get('cost',1.e4) for r,a in results])
    ids=np.argsort(costs)
    accepted=costs[ids[0]]+1.e-8<base@base
    dz=delta[ids[0]] if accepted else np.zeros_like(z0)
    m=.68*moving+.9*dz
    if len(flag)>=3:
        # Damped empirical Jacobian in a freshly sampled subspace.
        plus=np.stack([results[j][1] for j in flag]);minus=np.stack([results[j+n][1] for j in flag])
        B=.5*(plus-minus);C=.5*(plus+minus)-base
        g=np.diag(np.sum(C*C,1)*.51+.006*np.sum(B*B,1)+.00039)
        coeff=np.linalg.solve(B@B.T+g,B@base)
        direction=-np.tensordot(coeff,delta[flag],axes=1)
        direction*=min(1.,scale*2.7/(np.sqrt(np.mean(direction**2))+1.e-8))
    else:direction=dz+.5*m
    sd=np.clip(scale*(1.05 if accepted else .735),.009,.124)
    return z0+dz,m,direction,sd,int(ids[0]) if accepted else -1,len(flag)
def experiment(tag,i=0,seed=61932,epochs=54):
    assert require_worker() in ('A','B')
    root=Path('logs')/('sequence-'+tag+'-'+str(i))
    root.mkdir(parents=True,exist_ok=True)
    if (root/'summary.json').exists():return read(root/'summary.json')
    path=Path('servers',tag[6],'output/candidates',tag,'latest.npz')
    ns=0
    for j in read('queue/stride.json')['normal'][i:i+10]:
        d=ready(j,path);ns+=d['nsub']
        if d['ready']:break
    assert d['ready']
    tempo=min(66.,max(54.,d['period']*1.035));n=round(2.01*tempo)
    z=np.zeros((round(n/5.),26));sd=.047;moment=z.copy();direction=z.copy()
    r,base=compare_window((d,path,represent(z,n),tempo));ns+=r['nsub'];assert r['ok']
    rng=np.random.default_rng(seed)
    empty=step_trial((d,path,represent(z,n),0,root/'before.npz'))
    ns+=empty[0]['nsub'];print(tag,d['i'],n,'parent',round(r['cost'],2),check_events(empty[1],empty[0]),flush=True)
    hist=[];best=r;start=time.time()
    with concurrent.futures.ProcessPoolExecutor(5,mp_context=multiprocessing.get_context('fork'),initializer=init_worker) as pool:
        for gen in range(epochs):
            check()
            a=rng.normal(0.,sd,(16,*z.shape))
            a*=np.tile([.21,.24,.96,1.,.94,.89,.79,.94,1.1,1.,1.,1.,1.],2)
            # Mix broad perturbations and sparse muscle windows.
            for j in range(10):
                middle=int(rng.integers(len(z)))
                a[j]*=np.exp(-.5*((np.arange(len(z))-middle)/(2.2+j%4))**2)[:,None]*1.75
            a[13:]*=.45
            directed=rng.normal(0.,sd*.58,(4,*z.shape)) if gen==0 else np.stack([direction,.43*direction,1.65*direction+.18*moment,.94*moment])
            if gen>0 and not moment.any():directed[-1]=.23*a[0]
            proposals=np.clip(z+np.concatenate([a,-a,directed]),-1.6,1.6)
            jobs=[(d,path,represent(u,n),tempo) for u in proposals]
            out=list(pool.map(compare_window,jobs));ns+=sum(x[0]['nsub'] for x in out)
            # Derivative pairs are the first 32 only. Keep the directed candidates eligible for ranking.
            delta=proposals-z
            costs=np.array([s.get('cost',1.e4) for s,_ in out]);p=int(np.argmin(costs))
            new,m,du,sd,chosen,pairs=update(z,delta[:32],base,out[:32],sd,moment)
            if costs[p]+1.e-8<base@base:
                moment=.68*moment+.9*delta[p];z=proposals[p];best,base=out[p]
                chosen=p
            else:moment=.68*moment;chosen=-1
            direction=du
            hist.append(dict(epoch=gen,chosen=chosen,pairs=pairs,score=best,scale=float(sd)))
            compressed(root/f'batch-{gen:03}.npz',parameters=proposals,cost=costs,nsub=[row['nsub'] for row,_ in out],
                fall=[row['fall'] for row,_ in out],gap=[row['gap'] for row,_ in out],t=[row['ticks'] for row,_ in out])
            if gen%9==8:print(gen,round(best['cost'],3),round(best['force'],3),round(best['knee'],2),round(best['v'],2),round(sd,3),flush=True)
    trials=[]
    for u,k in [(np.zeros_like(z),'autonomous'),(z,'replay'),(z,'released')]:
        sec=0 if k=='replay' else 500
        f=root/(k+'.npz');s,x=step_trial((d,path,represent(u,n),sec,f));ns+=s['nsub']
        q=check_events(x[:n],s) if len(x)>=n else {}
        if k=='replay':assert s['v']==best['v'] and s['gap']==best['gap']
        print(tag,k,q.get('mean'),s['ticks'],s['ok'],flush=True)
        trials.append(dict(report=s,early=q))
    doc=dict(candidate=tag,profile={k:v for k,v in d.items() if k!='fragment'},seed=seed,baseline=r,source=sha('src/sequence_probe.py'),
             before=check_events(empty[1],empty[0]),updates=hist,physical=ns,time=time.time()-start,replay=trials,split='train',post_control_s=10,ppo=False)
    put(root/'summary.json',doc);return doc
if __name__=='__main__':
    for x in sys.argv[1:]:experiment(x)
