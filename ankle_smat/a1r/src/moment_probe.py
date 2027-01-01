"""Train-only contact and knee stop measurements using the 50 Hz controller clock."""
from host_gate import require_worker
require_worker()
from foot_moment import *
def packet_moment(job):
    i,n,w=job;w=align(w)
    assert i in read('queue/stride.json')['legal']
    e=sim();restore(e,i);leg=SimpleNamespace(e=e);init_lane(leg)
    assert e.bank is bank('train') and e.suit is None
    m,d=e.m,e.d;net=load()[1].actor
    a=[];f=[];q=[];h=[];z=[];gap=clear(d.qpos);assert gap>=-1.e-8
    for j in range(n):
        u=net(w,obs(e));a.append(u)
        q.append(d.qpos.copy());f.append(vertical(m,d,leg.feet));h.append(d.site_xpos[leg.heels].copy());z.append(limit(e))
        checked_step(e,u);gap=min(gap,e.min_gap)
        if e.fell or gap< -1.e-8:break
    speed=(d.qpos[e.x]-e.x0)/d.time;dr=e.prev_y-e.y0
    t=1. if n<500 else 2.
    f=np.asarray(f);h=np.asarray(h);z=np.asarray(z);q=np.asarray(q)
    ang=np.degrees(q[:,[6,11,12,23,28,29]].reshape(-1,2,3))*[1.,-1.,1.]
    g=features(ang,f,h,leg.leg,e.mg/9.81,(t,d.time)) if e.tick==n else None
    side,worst=error(g,desired()) if g is not None else (None,None)
    hits=events(f)[1]
    ids=np.argwhere(hits[int(t*HZ):]);repeat=int(np.sum(np.diff(ids[:,1])==0))
    use=bool(g is not None and not e.fell and gap>=-1.e-8)
    r=dict(i=i,speed=speed,drift=dr,clearance=gap,fall=e.fell,steps=e.tick,nsub=round(d.time/DT),repeated=repeat,ok=use,
          err=worst,side=side,split='train',hash=arr(e.bank['state'][i]),limit=n)
    if not use:return r,None
    data=dict(force=f,qpos=q,heel=h,action=np.asarray(a))
    r.update(release=release_profile(data))
    ref=desired()
    dc=(g['curves']-ref['curves'])/np.array(P['tol'][:4])[None,:,None]
    ds=(g['scalars']-ref['scalars'])/np.array(P['tol'][4:])
    np.testing.assert_allclose(np.c_[np.sqrt(np.mean(dc*dc,-1)),abs(ds)],np.asarray(r['side'])/P['tol'],rtol=2.e-9,atol=1.e-10)
    pressures=[]
    for j in (0,1):
        ticks=np.flatnonzero(hits[:,j]);ticks=ticks[ticks>=round(t*HZ)]
        vals=[]
        for aa,bb in zip(ticks[:-1],ticks[1:]):
            # Only finished cycles in the same window, no timing realignment.
            p=np.arange(bb-aa)/(bb-aa);idx=aa+np.flatnonzero((p>=.25)&(p<.46))
            if not len(idx):continue
            vals.append([np.mean(z[idx,j]),np.mean(z[idx,j]>.5),np.mean(ang[idx,j,1]),np.mean(ang[idx,j,2])])
        if not vals:return dict(r,ok=False,detail='no support samples'),None
        pressures.append(np.mean(vals,0))
    loads=np.stack(pressures)
    r.update(knee=loads)
    return r,np.r_[dc.ravel(),ds.ravel(),(speed-.9)/.09,dr/.42]
def build(w,seq,c):
    beta,fit,X=extension(w,seq,c)
    hidden=features_early(w,X)
    initial=features_early(w,np.vstack([d['obs'][:50] for d in seq]))
    load=np.clip(X[:,60:64].reshape(-1,2,2).sum(1)/.35,0.,1.)
    knee=-np.degrees(X[:,[9,8]]);ankle=np.degrees(X[:,[1,0]]);hip=np.degrees(X[:,[5,4]])
    rate=-np.degrees(X[:,[25,24]])
    close=np.clip((14.-knee-.045*rate)/11.,-.35,1.)*np.clip((24.-knee)/14.,0.,1.)
    loaded=close*load;single=loaded*(1.-load[:,::-1])
    deficit=np.clip((8.-ankle)/9.,-.48,1.)*loaded
    front=np.clip((hip-2.)/12.,0.,1.)*close
    aft=(hip<5.)*load*close
    arrival=np.clip((hip-7.)/10.,0.,1.)*(1.-load)*np.clip((21.-knee)/14.,0.,1.)
    # Encourage forward progression of the shank and coordinate calf, hamstring and hip response.
    rules=[(single,{5:-2.1,11:-1.27,12:1.52,4:1.15}),(deficit,{11:-1.13,10:1.65,12:1.58,5:-1.57,4:1.1}),
      (front,{8:-2.16,9:-1.12,7:1.38,2:.94,3:.61}),(front,{11:-1.05,12:1.91,4:.99,5:-1.28}),
      (loaded,{7:1.54,2:1.38,6:-.77,3:1.1}),(aft,{2:1.44,3:1.26,7:1.64,6:-1.28,9:-1.04}),
      (aft,{9:-1.17,8:-1.58,11:-.96,10:1.5,12:1.32,5:-1.58}),(arrival,{8:-1.87,9:-.71,2:.88,3:1.02,7:.81}),
      (arrival,{12:-1.45,4:-1.,11:.92,10:.78,5:.35}),(arrival[:,::-1],{7:-1.23,6:1.13,11:1.12,10:.83,9:.86,3:-.88})]
    d=np.zeros((len(X),len(rules),2,13))
    for j,(signal,mus) in enumerate(rules):
        for i,v in mus.items():d[:,j,:,i]=signal*v
    cov=hidden.T@hidden/len(hidden)+c['guard']*initial.T@initial/len(initial)+np.eye(129)*c['ridge_fit']
    b=np.linalg.solve(cov,hidden.T@d.reshape(len(X),-1)/len(X)).T.reshape(-1,26,129)
    directions=np.concatenate([beta,b])
    assert directions.shape==(44,26,129) and np.isfinite(directions).all()
    return directions,dict(fit,dimension=len(directions)),X
def cost(r,y,c):
    if not r['ok']:return penalty(r,y,c)+65.
    knee=np.asarray(r['knee'])
    limit,pressed=c['stop_cost']
    # Exerting a large stop torque should not look like a small change in a saturated joint angle.
    x=limit*np.maximum(knee[:,0]-7.,0.)/42.+pressed*knee[:,1]
    bend=np.maximum(0.,8.-knee[:,2])/10.
    return float(penalty(r,y,c)+.45*x.mean()+.55*x.max()+1.75*bend.max())
def score(rows,c):
    a=np.array([cost(r,y,c) for r,y in rows])
    return float(.78*a.mean()+.22*a.max())
def compare(tag):
    assert require_worker() in ('A','B') and tag in ['cycle-A-00154','cycle-B-00055']
    path=Path('servers',tag[6],'output/candidates',tag,'latest.npz');w=weights(path)
    out=Path('logs','muscle-'+tag);t=read(out/'summary.json')
    c=dict(t['config'],weights=[.2,4.6,.29,3.68,1.57,.89,1.2],stop_cost=[9.,2.])
    assert t['policy']==sha(path) and not (out/'directions.json').exists()
    ids=t['ids'][:5];n=318
    with concurrent.futures.ProcessPoolExecutor(5,mp_context=multiprocessing.get_context('fork'),initializer=init_worker) as pool:
        samples=list(pool.map(serialize_sweep,[(i,400,w,True) for i in t['build']]))
        beta,fit,x=build(w,[q for r,q in samples if r['ok']],c)
        ns=sum(r['nsub'] for r,q in samples)
        batch=np.vstack([np.zeros(44)]+[a*np.eye(44)[34:] for a in [.35,.85,-.35,1.36]])
        original=list(pool.map(checked_packet,[(i,n,w) for i in ids]));ns+=sum(r['nsub'] for r,y in original)
        results=[]
        for j in range(0,len(batch),4):
            check()
            req=[(i,n,apply(w,beta,v)) for v in batch[j:j+4] for i in ids]
            rows=list(pool.map(packet_moment,req));ns+=sum(r['nsub'] for r,y in rows)
            if not j:
                for (r,y),(q,u) in zip(original,rows[:len(ids)],strict=True):
                    assert all(r[k]==q[k] for k in ['i','speed','drift','ok','hash','repeated','nsub','clearance','fall'])
                    if r['ok']:np.testing.assert_array_equal(u,y)
            for i in range(0,len(rows),len(ids)):
                group=rows[i:i+len(ids)]
                moments=[r['knee'] for r,y in group if r['ok']]
                results.append(dict(score=score(group,c),summary=profile(group),knee=np.mean(moments,(0,1)) if moments else None,rows=[r for r,y in group]))
            print(tag,j,round(min(d['score'] for d in results),3),flush=True)
    compressed(out/'probe.npz',coeff=batch,directions=beta)
    put(out/'directions.json',dict(source=sha('src/moment_probe.py'),foot=sha(out/'foot.json'),platform=H,policy=sha(path),fit=fit,tag=tag,archive=sha(out/'probe.npz'),
       split='train',settings=c,physical=ns,ids=ids,results=results,ppo=False))
if __name__=='__main__':
    for name in sys.argv[1:]:compare(name)
