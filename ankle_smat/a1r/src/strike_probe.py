"""Short interventions from cloned states of the original closed loop. Ordinary training starts only.
The pulse clock labels offline sensitivities. It is never part of the student's inputs or inference.
"""
from host_gate import require_worker
require_worker()
from axis_basis import *
from landing import snap,rewind
PROBES=[(p,j,m) for p in [-9,-5,-1,4,10,16] for j in [0,1] for m in range(2,13)]
KEYS=['hit_index','approach_m_s','flexion_at_strike_deg','flexion_80_240_deg','flexion_240_400_deg','fore_0_80_BW','hind_0_80_BW','sagittal_speed','change_in_height','lateral_speed','raw_peak_BW']
OFFSET=13
DURATION=41
def stride_from(job):
    i,leg,w=job
    e=sim();restore(e,i)
    assert e.suit is None and e.bank is bank('train') and i in read('queue/stride.json')['normal'] and clear(e.d.qpos)>=-1.e-8
    force=[];feet=foot_ids(e.m);net=load()[1].actor;w=align(w);clones={}
    for k in range(272):
        if k>=83:clones[k]=snap(e)
        force.append(vertical(e.m,e.d,feet))
        checked_step(e,net(w,obs(e)))
        if e.fell or e.min_gap< -1.e-8:break
    force=np.array(force)
    mark=np.flatnonzero(events(force)[1][:,leg])
    candidates=[(int(t),int(u-t)) for t,u in zip(mark,mark[1:]) if t>=96 and 44<=u-t<=80 and t+29<len(force)]
    if not candidates:return dict(i=i,leg=leg,split='train',steps=round(e.d.time/DT),found=False)
    t,period=candidates[-1];start=t-OFFSET
    state=clones[start]
    return dict(i=i,leg=leg,split='train',steps=round(e.d.time/DT),found=True,fragment=state,period=period,initial=arr(e.bank['state'][i]),
                time=t,replay=force[start:start+DURATION])
def test_one(job):
    d,w,design=job
    w=align(w);e=sim();s=d['leg'];feet=foot_ids(e.m);act=load()[1].actor
    assert d['split']=='train' and d['initial']==arr(e.bank['state'][d['i']]) and d['found']
    assert e.suit is None and design.shape==(DURATION,26) and np.isfinite(design).all()
    rewind(e,d['fragment']);assert e.tick==d['time']-OFFSET
    h=e.d.qpos[e.height];steps=0;rows=[];f=[]
    for x in design:
        y=e.d
        a=act(w,obs(e))
        f.append(vertical(e.m,y,feet))
        rows.append([y.site('rl'[s]+'_heel_btm').xpos[2],-np.degrees(y.qpos[11+17*s]),y.qvel[e.x]])
        checked_step(e,np.clip(a+x.astype(a.dtype),-1.,1.));steps=round(y.time/DT)-(d['time']-OFFSET)*24
        if e.fell or e.min_gap< -1e-8:break
    forces=np.asarray(f)
    if not design.any():np.testing.assert_allclose(forces,d['replay'],rtol=1.e-8,atol=1.e-6)
    hits=np.flatnonzero(events(forces)[1][:,s])
    hits=hits[(hits>=6)&(hits<=20)]
    if len(hits)!=1 or steps!=DURATION*24 or e.fell or e.min_gap< -1.e-8:return steps,None
    k=hits[0];z,theta,v=np.array(rows).T
    F=forces/e.mg
    # Keep the unmodified event detector. Two samples before contact are used to measure approach speed.
    return steps,np.array([k-OFFSET,(z[k-2]-z[k-4])*25,theta[k],theta[k+4:k+12].mean(),theta[k+12:k+20].mean(),
                      F[k:k+4,s].mean(),F[k:k+4,1-s].mean(),v[k+14:k+20].mean(),e.d.qpos[e.height]-h,e.vy,F[k-1:k+6,s].max()])
def perturb(s,x):
    q=np.zeros((DURATION,2,13))
    assert len(x)==len(PROBES) and np.isfinite(x).all()
    grid=np.arange(DURATION)-OFFSET
    for z,(t,contra,m) in zip(x,PROBES):
        if z:q[:,s^contra,m]+=z*np.maximum(0.,1.-np.abs(grid-t)/3.)
    return q.reshape(DURATION,26)
def diagnostic(name):
    assert require_worker() in ('A','B')
    path=Path('servers',name[6],'output/candidates',name,'latest.npz')
    w=weights(path);v=read('queue/stride.json')
    d=np.eye(len(PROBES))*.34
    x=np.vstack([np.zeros(len(PROBES)),d,-d])
    with concurrent.futures.ProcessPoolExecutor(5,mp_context=multiprocessing.get_context('fork'),initializer=init_worker) as pool:
        base=list(pool.map(stride_from,[(j,t%2,w) for t,j in enumerate(v['normal'][:8])]))
        found=[g for g in base if g['found']][:6]
        assert len(found)>=4
        data=list(pool.map(test_one,[(g,w,perturb(g['leg'],z)) for g in found for z in x],chunksize=3))
    f=Path('logs','strike-'+name)
    y=np.array([v if v is not None else np.full(len(KEYS),np.nan) for n,v in data]).reshape(len(found),len(x),len(KEYS))
    assert np.isfinite(y[:,0]).all()
    compressed(f.with_suffix('.npz'),probe=x,result=y)
    put(f.with_suffix('.json'),dict(role='mechanism only',split='train',labels=KEYS,policy=sha(path),archive=sha(f.with_suffix('.npz')),source=sha('src/strike_probe.py'),
        probes=PROBES,steps=sum(n for n,v in data)+sum(g['steps'] for g in base),unusable=int(np.isnan(y[:,:,0]).sum()),trials=len(data),
        cases=[{k:d for k,d in g.items() if k not in ['fragment','replay']} for g in base],used=[g['i'] for g in found]))
    print(name,'baseline',np.round(y[:,0].mean(0),3),'available',np.isfinite(y[:,:,0]).sum())
    coeff=np.nanmean(y[:,1:]-y[:,0:1],0)
    for j in [1,2,3,4,5,6]:
        a=coeff[:,j] if j!=5 else -coeff[:,j]
        top=np.argsort(np.nan_to_num(a))[-4:][::-1]
        print(KEYS[j],[(PROBES[i%len(d)],'+' if i<len(d) else '-',round(float(coeff[i,j]),3)) for i in top])
if __name__=='__main__':
    for s in sys.argv[1:]:diagnostic(s)
