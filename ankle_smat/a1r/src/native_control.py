"""Training-only perturbations in a physical landing window. No modified state or external force."""
from host_gate import require_worker
require_worker()
from impact_speed import *
from reference_impact import sustained
from gait import lowpass
BEFORE=17
STEPS=44
KNOTS=np.array([-15.,-11.,-7.,-4.,-2.,1.,5.,9.,14.])
def example(job):
    i,side,w=job
    e=sim();restore(e,i)
    assert e.suit is None and e.bank is bank('train') and i in read('queue/stride.json')['normal'] and clear(e.d.qpos)>=0
    net=load()[1].actor;w=align(w);feet=foot_ids(e.m);copies={};force=[]
    for t in range(278):
        if t>=78:copies[t]=snap(e)
        force.append(vertical(e.m,e.d,feet))
        checked_step(e,net(w,obs(e)))
        if e.fell or e.min_gap< -1.e-8:break
    f=np.asarray(force);marks=np.flatnonzero(events(f)[1][:,side])
    z=[(int(t),int(u-t)) for t,u in zip(marks,marks[1:]) if t>=97 and 42<=u-t<=84]
    row=dict(split='train',i=i,side=side,legal=arr(bank('train')['state'][i]),steps=round(e.d.time/DT),admitted=bool(z))
    if not z:return row
    t,period=z[-1];start=t-BEFORE
    return dict(row,snapshot=copies[start],f=f[start:start+STEPS],period=period,tick=start)
def wave(c):
    assert c.shape==(len(KNOTS),26) and np.isfinite(c).all()
    knots=np.r_[-BEFORE,KNOTS,19.]
    labels=np.arange(STEPS)-BEFORE
    return np.clip(np.stack([np.interp(labels,knots,np.r_[0.,a,0.]) for a in c.T],1),-1.65,1.65).astype('f')
def solve(job):
    d,w,c,ref=job
    e=sim();m,x=e.m,e.d
    assert e.bank is bank('train') and e.suit is None and not e.other_forces.any()
    assert d['admitted'] and d['split']=='train' and d['legal']==arr(bank('train')['state'][d['i']])
    assert m.opt.integrator==mj.mjtIntegrator.mjINT_EULER and e.nsub==24
    rewind(e,d['snapshot'])
    assert e.tick==d['tick']
    net=load()[1].actor;w=align(w);feet=foot_ids(e.m);side=d['side'];other=1-side
    site=m.site('rl'[side]+'_heel_btm').id;toe=m.site('rl'[side]+'_toe_btm').id
    l,r=11+17*side,11+17*other
    dz=wave(c)
    if side:dz=dz.reshape(-1,2,13)[:,::-1].reshape(-1,26)
    state=[];raw=[];foot=[];mu=[];z0=x.qpos[e.height];p=x.qpos[e.x];y=e.prev_y;gap=clear(x.qpos)
    for j,a in enumerate(dz):
        b=net(w,obs(e))
        x.ctrl[:]=.5+.5*np.clip(b+a,-1.,1.)
        mu.append(x.ctrl.copy());state.append(x.qpos.copy())
        e.min_gap=clear(x.qpos)
        for k in range(24):
            x.qfrc_applied[:]=0.
            front=-np.degrees(x.qpos[l]);back=-np.degrees(x.qpos[r])
            mj.mj_step(m,x)
            e.integral+=float(x.act@x.act)*DT
            if 7<=j<37 or not k:
                raw.append(vertical(m,x,feet))
                foot.append([x.subtree_com[0,2],x.site_xpos[site,2],x.site_xpos[toe,2],front,back,j*24+k])
            e.min_gap=min(e.min_gap,clear(x.qpos))
            e.fell=bool(x.qpos[e.height]<.70)
            if e.fell:break
        advance(e);gap=min(gap,e.min_gap)
        if x.warning.number.any() or not np.isfinite(x.qvel).all():raise ArithmeticError('solver')
        if e.fell or gap< -1.e-8:break
    ns=round(x.time/DT)-24*d['tick']
    if ns!=24*STEPS or e.fell or gap< -1.e-8:return ns,None
    q=np.array(foot);idx=q[:,5].astype(int)
    f=np.array(raw)
    measured=f[idx%24==0]
    if not np.any(c):np.testing.assert_allclose(measured,d['f'],atol=1.e-6,rtol=1.e-8)
    on,hits=events(measured)
    events0=np.flatnonzero(hits[:,side])
    if len(events0)!=1 or not 12<=events0[0]<=23:return ns,None
    t=int(events0[0])
    if not on[t-2,other] or not all(on[t:t+9,side]) or hits[t-3:t+10,other].any():return ns,None
    first=np.flatnonzero((idx>=7*24)&(idx<t*24-24)&(f[:,side]<20.))
    if not len(first):return ns,None
    b=int(first[-1])+1
    if idx[b]<9*24 or idx[b]+241>=37*24 or np.any(f[b:b+4,side]<20.) or q[b,2]<q[b,1]:return ns,None
    assert idx[b+240]-idx[b-48]==288
    contact=f[b:b+240][:,[side,other]]/e.mg
    real=ref[240:480]
    w0=(q[b-12,1]-q[b-48,1])/(36.*DT)
    v0=(q[b+6,0]-q[b-6,0])/(12.*DT)
    v1=(q[b+54,0]-q[b+42,0])/(12.*DT)
    vel=9.81*DT*np.cumsum(contact.sum(1)-1.)+v0
    v=(x.qpos[e.x]-p)*HZ/STEPS
    y=e.prev_y-y
    dt=idx[b]*DT-BEFORE/HZ
    angles=q[b:b+240,3:5]
    main=(contact-real[:,:2]).reshape(20,12,2).mean(1)
    vz=(vel-real[:,2]).reshape(20,12).mean(1)
    knee=(angles-real[:,4:6]).reshape(20,12,2).mean(1)
    approx=lowpass(measured,15)/e.mg
    phase=np.arange(14)*100./d['period']
    toe_error=approx[t:t+14,side]-np.interp(phase,np.arange(101),desired()['curves'][side,3])
    package=[v,y,x.qpos[e.height],x.qvel[e.x],e.vy,x.qvel[e.height],float(gap),float(dt),w0,v0,v1,q[b,3],q[b,4],float(contact[:48,0].mean()),
            float(contact[72,1]),float(contact[:72,0].max()),float(q[b+120,3]),float(q[b+120,4]),float(angles[:,0].mean())]
    return ns,np.r_[package,main.ravel(),vz,knee.ravel(),toe_error]
def energy(x,base):
    d=(x[:6]-base[:6])/[.059,.042,.021,.155,.119,.17]
    main=x[19:59];vz=x[59:79];knee=x[79:119];sampled=x[119:133]
    return np.r_[d*.52, max(0.,.014-x[6])/.009,(x[7]+.03)/.041,(x[8]+.12)/.21,(x[9]+.17)/.11,(x[10]+.11)/.078,
          (x[11]-3.)/4.,(x[12]-11.)/6.5,(x[13]-.185)/.145,(x[14]-.875)/.19,max(0.,x[15]-.83)/.225,
          (x[16]-12.)/7.,(x[17]-19.)/10.,main/.136/np.sqrt(20.),vz/.086/np.sqrt(20.),
          knee/8./np.sqrt(20.),sampled/.147/np.sqrt(14.)]
def vary(rng,step,scale):
    shape=(12,len(KNOTS),26)
    v=rng.normal(size=shape)*np.tile([.21,.27,1.05,.79,.98,.96,1.16,.95,1.,1.,1.,1.05,1.1],2)
    for j in range(12):
        if j<8:
            center=(step+2*j)%len(KNOTS)
            v[j]*=(.21+1.44*np.exp(-.5*((np.arange(len(KNOTS))-center)/1.15)**2))[:,None]
        if j%3==0:v[j,:,13:]*=.2
        if j%3==1:v[j,:,:13]*=.2
        if j>=10:v[j]*=.34
    return v*scale
def loss(values,anchor,coef):
    v=np.array([np.mean(energy(x,b)**2) if x is not None else 80. for x,b in zip(values,anchor,strict=True)])
    return float(.68*v.mean()+.32*v.max()+.084*np.mean(coef**2))
def local_move(leader,rows,p,base,anchor):
    viable=[j for j in range(12) if all(x is not None for x in rows[j]+rows[j+12])]
    delta=(p[:12]-p[12:])*.5
    if len(viable)<3:return None
    def residual(g):return np.concatenate([energy(x,b) for x,b in zip(g,anchor,strict=True)])
    R=residual(base);E=np.stack([.5*(residual(rows[i])-residual(rows[i+12])) for i in viable])
    drift=np.stack([.5*(residual(rows[i])+residual(rows[i+12]))-R for i in viable])
    gram=E@E.T
    diag=.003+.4*np.sum(drift*drift,1)+.037*np.diag(gram)
    move=[]
    for scale in [.26,1.,6.]:
        step=np.linalg.solve(gram+np.diag(diag*scale),-E@R)
        d=np.tensordot(step,delta[viable],axes=1)
        move.append(d*min(1.,3.7/(np.linalg.norm(d)+1.e-8)))
    return move
def study(tag,k,pool):
    assert require_worker() in ('A','B') and tag in ['cycle-A-00185','cycle-B-00061']
    dest=Path('logs','native-'+tag);dest.mkdir(exist_ok=True)
    assert not (dest/'summary.json').exists()
    n=read('logs/native/summary.json');assert n['source']==sha('src/reference_impact.py') and n['n']==7 and n['development']
    ref=np.asarray(n['mean']);assert ref.shape==(601,6)
    path=Path('servers',tag[6],'output/candidates',tag,'latest.npz');w=weights(path)
    assert sha(path)==read('logs/'+tag[6]+'-candidates-'+tag+'-sync.json')['files']['latest.npz']
    batches=read('queue/stride.json')['normal'][27:45]
    t0=time.time();check()
    start=list(pool.map(example,[(i,j%2,w) for j,i in enumerate(batches)]))
    total=sum(d['steps'] for d in start)
    found=[d for d in start if d['admitted']]
    summary=[{a:v for a,v in d.items() if a not in ('snapshot','f')} for d in start]
    def batch(label,params,events):
        nonlocal total
        p=dest/(label+'.npz')
        params=np.asarray(params)
        jobs=[(d,w,c,ref) for c in params for d in events]
        results=list(pool.map(solve,jobs))
        size=sum(n for n,q in results);total+=size
        compressed(p,coef=params,results=[q if q is not None else np.zeros(133) for n,q in results],
           valid=[q is not None for n,q in results],use=[d['i'] for d in events],substeps=[n for n,q in results])
        m=len(events);groups=[x for n,x in results]
        return [groups[j:j+m] for j in range(0,len(results),m)]
    zero=np.zeros((len(KNOTS),26))
    raw=batch('baseline',[zero],found)[0]
    ids=[j for j,x in enumerate(raw) if x is not None]
    use=sorted([j for side in [0,1] for j in [a for a in ids if found[a]['side']==side][:2]])
    bench=[j for j in ids if j not in use]
    assert len(use)==4 and len(bench)>=4
    subset=[found[j] for j in use];anchor=[raw[j] for j in use]
    label=lambda g:np.round(np.mean(np.stack(g),0)[[0,8,9,10,11,12,13,14,16]],3).tolist()
    print(tag,'base',len(bench),label(anchor),flush=True)
    actor=zero;path0=zero;scale=.12
    current=anchor;history=[];keep=[zero]
    rng=np.random.default_rng(15604+k)
    for gen in range(72):
        check()
        d=vary(rng,gen,scale);p=np.clip(actor+np.vstack((d,-d)),-1.95,1.95)
        g=batch(f'trial-{gen:03}',p,subset)
        vals=[loss(group,anchor,u) for group,u in zip(g,p,strict=True)]
        step=local_move(actor,g,p,current,anchor)
        if step is None:
            drift=p[np.argsort(vals)[:4]].mean(0)-actor
            move=rng.normal(size=(8,len(KNOTS),26))*scale*.58+drift+.3*path0
        else:
            a,b,c=step
            move=np.stack([.43*a,a,1.77*a,b,.6*b,1.72*b+.2*path0,c,1.42*c+.4*path0])
        p1=np.clip(actor+move,-1.95,1.95);g1=batch(f'predict-{gen:03}',p1,subset)
        vals.extend([loss(group,anchor,u) for group,u in zip(g1,p1,strict=True)])
        j=int(np.argmin(vals));accepted=vals[j]<loss(current,anchor,actor) and all(x is not None for x in (g+g1)[j])
        if accepted:
            best=np.concatenate([p,p1])[j];path0=.65*path0+.78*(best-actor)
            actor=best;current=(g+g1)[j]
        else:path0=.66*path0
        scale=float(np.clip(scale*(1.06 if accepted and j<24 else .992 if accepted else .805),.009,.225))
        history.append(dict(step=gen,cost=loss(current,anchor,actor),selected=j if accepted else -1,scale=scale,predicted=step is not None))
        if (gen+1)%12==0:
            print(tag,gen+1,round(history[-1]['cost'],4),label(current),flush=True)
            keep.append(actor.copy())
            if gen in (23,47):scale=max(.066,scale)
    extra=[found[j] for j in bench]
    group=batch('checks',keep,extra)
    replay=batch('repeat',[actor],subset)[0]
    np.testing.assert_array_equal(current,replay)
    output=[]
    for j,g in enumerate(group):
        matched=[i for i,x in enumerate(g) if x is not None]
        output.append(dict(index=j,n=len(matched),old=label([group[0][i] for i in matched]) if matched else None,new=label([g[i] for i in matched]) if matched else None))
    summary0=dict(tag=tag,source=sha('src/native_control.py'),ref=sha('logs/native/summary.json'),records=summary,training=[found[j]['i'] for j in use],
       confirm=[found[j]['i'] for j in bench],platform=H,split='train',physical=total,seconds=time.time()-t0,study=history,paired=output,
       ppo=False,teacher=False,initial=label(anchor),final=label(current),repeat=True,policy=sha(path),files={p.name:sha(p) for p in dest.glob('*.npz')})
    put(dest/'summary.json',summary0)
    print(tag,'complete',total,output[-1],flush=True)
if __name__=='__main__':
    with concurrent.futures.ProcessPoolExecutor(6,mp_context=multiprocessing.get_context('fork'),initializer=init_worker) as pool:
        for j,tag in enumerate(['cycle-A-00185','cycle-B-00061']):study(tag,j,pool)
