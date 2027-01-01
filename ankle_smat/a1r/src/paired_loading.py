"""Learn a bilateral load exchange in isolated ordinary training windows. Never use this pulse at evaluation."""
from host_gate import require_worker
require_worker()
from tone_study import *
from gait import lowpass
from training_buffer import align
from landing import rewind
from strike_probe import DURATION,OFFSET,stride_from
KNOT=np.array([-10,-6,-2,2,6,11,17,22])
BUNDLES=[
    (0,{2:.67,3:.53,9:-.57,8:-.27}), (0,{9:.64,8:.48,2:-.41,3:-.52}),
    (0,{7:.67,6:-.56,8:.38}), (0,{6:.63,7:-.55,2:.32,8:-.47}),
    (0,{12:-.78,4:-.48,11:.58,10:.37}), (0,{12:.53,4:.43,11:-.53,10:-.56}),
    (0,{10:.74,11:-.66,7:.47,8:-.43}), (0,{2:.35,3:.45,7:.72,8:-.63,9:-.67,6:-.31}),
    (1,{10:.5,11:.72,12:-.63,4:-.52}), (1,{10:-.61,11:-.54,12:.68,4:.48}),
    (1,{5:.76,4:-.64,12:-.3}), (1,{9:.73,8:.41,2:-.65,3:-.54,7:-.24}),
    (1,{6:.72,7:-.63,2:.33,8:-.55}), (1,{7:.73,8:.42,6:-.61,2:-.31}),
    (1,{2:.57,3:.76,8:-.74,9:-.49}), (1,{10:.78,11:-.68,2:.31,7:.47})
]
def waveform(z):
    assert z.shape==(len(KNOT),len(BUNDLES)) and np.isfinite(z).all()
    g=np.zeros((len(BUNDLES),2,13))
    for i,(side,spec) in enumerate(BUNDLES):
        for m,v in spec.items():g[i,side,m]=v
    x=z@g.reshape(len(g),-1)
    return np.clip(np.column_stack([np.interp(np.arange(DURATION)-OFFSET,np.r_[-13,KNOT,27],np.r_[0.,t,0.]) for t in x.T]),-1.6,1.6).reshape(DURATION,2,13)
def exchange(job):
    d,w,delta=job
    e=sim();net=load()[1].actor;w=align(w)
    assert d['split']=='train' and d['i'] in read('queue/stride.json')['normal'] and d['initial']==arr(bank('train')['state'][d['i']])
    assert d['found'] and e.suit is None and not e.other_forces.any()
    rewind(e,d['fragment']);s=d['leg'];feet=foot_ids(e.m);x=e.d.qpos[e.x];y=e.prev_y
    assert e.tick==d['time']-OFFSET and delta.shape==(DURATION,2,13)
    data=[]
    for a in delta:
        f=vertical(e.m,e.d,feet)
        data.append([*f,-np.degrees(e.d.qpos[11+17*s]),e.d.site('rl'[s]+'_heel_btm').xpos[2],e.d.qpos[e.height],e.d.qvel[e.x],e.vy])
        act=net(w,obs(e));ctrl=np.clip(act+(a if s==0 else a[::-1]).reshape(26).astype(act.dtype),-1.,1.)
        checked_step(e,ctrl)
        if e.fell or e.min_gap< -1.e-8:break
    n=round(e.d.time/DT)-(d['time']-OFFSET)*24
    if n!=24*DURATION or e.fell or e.min_gap< -1.e-8:return n,None
    records=np.array(data);f=records[:,:2]
    if not delta.any():np.testing.assert_allclose(f,d['replay'],rtol=1.e-8,atol=1.e-6)
    touch,hit=events(f);ix=np.flatnonzero(hit[:,s])
    if len(ix)!=1 or not 7<=ix[0]<=18:return n,None
    t=int(ix[0]);op=1-s
    if not touch[t-2,op] or hit[t-2:t+11,op].any() or not touch[t:t+11,s].all():return n,None
    g=lowpass(f,15)/e.mg;k=lowpass(records[:,2],6);heel=records[:,3]
    # Use the actual event and the parent's previous cadence estimate. The reference remains unshifted.
    phase=100.*np.arange(18)/d['period'];ref=desired()['curves']
    loading=np.interp(phase,np.arange(101),ref[s,3])
    angle=np.interp(phase,np.arange(101),ref[s,1])
    push=np.interp(50.+phase,np.arange(101),ref[op,3])
    speed=(e.d.qpos[e.x]-x)*HZ/DURATION;dr=e.prev_y-y
    return n,np.r_[t-OFFSET,(heel[t-2]-heel[t-4])*25,speed,dr,e.d.qpos[e.height],records[-6:,5].mean(),records[-6:,6].mean(),np.min(records[:,4]),
         g[t:t+18,s]-loading,g[t:t+18,op]-push,k[t:t+18]-angle,np.max(f[t-2:t+10,s])/e.mg,g[t,s],g[t+3,op],k[t+7]]
def penalties(out,z,base,variant):
    # Use matched motion of the unperturbed window as the reference for terminal balance.
    data=np.array([np.full(66,np.nan) if r is None else r for n,r in out]).reshape(len(z),len(base),66)
    ok=np.isfinite(data).all(2)
    a=np.nan_to_num(data)
    drift=(a[:,:,2:7]-base[None,:,2:7])/[.11,.061,.022,.24,.21]
    norm=lambda t:np.sqrt(np.mean(t*t,axis=2))
    transfer=norm(a[:,:,8:26])+.93*norm(a[:,:,26:44])
    bend=norm(a[:,:,44:62])
    penalty=.31*norm(drift)+.043*np.abs(a[:,:,0])+2.*np.maximum(0.,.835-a[:,:,7])
    cost=(4.55 if variant==0 else 3.85)*transfer+(.105 if variant==0 else .17)*bend+penalty+.32*np.maximum(0.,a[:,:,62]-1.19)
    cost=np.where(ok,cost,23.)
    aggregate=.76*cost.mean(1)+.24*cost.max(1)+.12*np.mean(z**2,(1,2))
    return aggregate,data
def probe(name,seed=6447):
    assert require_worker() in ('A','B')
    file=Path('servers',name[6],'output/candidates',name,'latest.npz');w=weights(file)
    q=read('queue/stride.json');rng=np.random.default_rng(seed)
    source=q['normal'][:16];count=0;start=time.time()
    with concurrent.futures.ProcessPoolExecutor(5,mp_context=multiprocessing.get_context('fork'),initializer=init_worker) as pool:
        raw=list(pool.map(stride_from,[(i,j%2,w) for j,i in enumerate(source)]));count+=sum(d['steps'] for d in raw)
        cases=[d for d in raw if d['found']]
        def run(z,ids):
            nonlocal count
            result=list(pool.map(exchange,[(d,w,waveform(x)) for x in z for d in ids],chunksize=2))
            count+=sum(n for n,r in result)
            return result
        zero=np.zeros((1,len(KNOT),len(BUNDLES)))
        ref=run(zero,cases)
        good=[j for j,(n,r) in enumerate(ref) if r is not None]
        used=[cases[j] for j in good]
        baseline=np.stack([ref[j][1] for j in good])
        assert len(used)>=9 and {v['leg'] for v in used[:6]}=={0,1}
        selected=[zero[0]];hist=[];samples=[]
        for variant in [0,1]:
            center=zero[0].copy();scale=np.full_like(center,.235);best=zero[0].copy()
            for it in range(24):
                idx=rng.choice(6,4,replace=False)
                z=np.clip(center+scale*rng.normal(size=(40,*center.shape)),-1.3,1.3)
                z[0]=best;z[1]=center;z[2]=.71*best;z[3]=1.15*best
                if it==0:z[1:4]=rng.normal(0,.12,size=z[1:4].shape)
                out=run(z,[used[i] for i in idx]);value,measures=penalties(out,z,baseline[idx],variant)
                elite=np.argsort(value)[:7];best=z[elite[0]].copy()
                center=.27*center+.73*np.mean(z[elite],0)
                scale=np.clip(.39*scale+.61*np.std(z[elite],axis=0),.042,.39)
                if it in [7,15,23]:selected.extend([best,.62*best,center])
                hist.append(dict(variant=variant,generation=it,ids=idx,loss=value,best=int(elite[0])))
                samples.append((z,measures))
                if it%6==5:print(name,variant,it,round(value.min(),3),count,flush=True)
        all0=np.stack(selected)
        out=run(all0,used);loss,y=penalties(out,all0,baseline,0)
    archive=Path('logs','exchange-'+name)
    compressed(archive.with_suffix('.npz'),selected=all0,measures=y,base=baseline,proposals=np.array([z for z,t in samples]),observations=np.array([t for z,t in samples]),delta=np.array([waveform(z) for z in all0]))
    put(archive.with_suffix('.json'),dict(archive=sha(archive.with_suffix('.npz')),actor=sha(file),name=name,source=sha('src/paired_loading.py'),platform=H,scope='A1-R',mode='bare',split='train',
        evidence_only=True,seconds=time.time()-start,physical=count,ids=source,retained=good,cases=[{k:t for k,t in d.items() if k not in ['fragment','replay']} for d in raw],
        indices=[d['i'] for d in used],legs=[d['leg'] for d in used],optimization=6,history=hist,forecast_loss=loss))
    for i in np.r_[0,np.argsort(loss)[:3]]:
        a=y[i,6:];r=a[np.isfinite(a).all(1)]
        print(name,i,len(r),'of',len(a),np.round(np.r_[r[:,[1,2,62,63,64,65]].mean(0),[np.sqrt((r[:,j:j+18]**2).mean(1)).mean() for j in [8,26,44]]],3))
if __name__=='__main__':
    for name in sys.argv[1:]:probe(name)
