"""Search a smooth excitation residual from a complete cloned training reset only."""
from host_gate import require_worker
require_worker()
from diagnose import *
from collections import defaultdict
import copy
KEY=mj.mjtState.mjSTATE_INTEGRATION
@lru_cache(None)
def base_start(i,mode):
    e=sim(mode);e.reset(i)
    assert e.bank is bank('train') and clear(e.d.qpos)>=-1e-8
    s=np.empty(mj.mj_stateSize(e.m,KEY));mj.mj_getState(e.m,e.d,s,KEY)
    env={k:copy.deepcopy(getattr(e,k)) for k in ['tick','fell','x0','y0','prev_y','vy','integral','previous_request','previous_force','other_forces']}
    return (s,env,obs(e),None if e.suit is None else e.suit.stroke.copy())
def restore(e,i):
    state,atts,ob,stroke=base_start(i,e.mode)
    m,d=e.m,e.d
    mj.mj_resetData(m,d);mj.mj_setState(m,d,state,KEY)
    for key,value in atts.items():setattr(e,key,copy.deepcopy(value))
    if e.suit:e.suit.reset();e.suit.stroke=stroke.copy()
    mj.mj_forward(m,d);mj.mj_setState(m,d,state,KEY)
    assert np.array_equal(ob,obs(e)) and d.time==0
def residual(params,frames):
    # Two legs, six synergies per leg or an expanded direct basis, time-interpolated.
    knots,k=params.shape;out=np.empty((frames,26))
    if k==12:
        basis=np.zeros((6,13))
        basis[0,[10,11,12]]=[.8,1.,-.7]
        basis[1,[2,3,9]]=[.8,.7,-.9]
        basis[2,[6,7,8]]=[1.,-1.,-.4]
        basis[3,[0,1]]=[1.,-1.]
        basis[4,[9,8,3]]=[1.,.5,-.4]
        basis[5,[4,5,12]]=[.6,-.3,1.]
        params=(params.reshape(knots,2,6)@basis).reshape(knots,26)
    t=np.linspace(0,knots,frames,endpoint=False)
    x=np.vstack([params,np.zeros(26)])
    for j in range(26):out[:,j]=np.interp(t,np.arange(knots+1),x[:,j])
    return out
@lru_cache(None)
def policy_at(path):return weights(path)
def branch(job):
    i,mode,params,n,tail,path,save=job
    e=sim(mode);restore(e,i);m,d=e.m,e.d;feet=foot_ids(m);delta=residual(params,n);z=np.zeros(2)
    penalty=0.;first=None;lim=clear(d.qpos);t0=time.monotonic()
    a=[];x=[];u=[];q=[];v=[];act=[];grf=[];coords=[];tape=[];timeline=[];alive=0;contact=0;flight=0;maxflight=0
    last=np.array([d.site(s+'_heel_btm').xpos.copy() for s in 'rl']);w=policy_at(path);actor=load()[1].actor
    for f in range(tail):
        ob=obs(e);pi=actor(w,ob);cmd=np.clip(pi+(delta[f] if f<n else 0.),-1,1)
        if save:
            a.append(cmd);x.append(ob);u.append(pi);q.append(d.qpos.copy());v.append(d.qvel.copy());act.append(d.act.copy())
            grf.append(vertical(m,d,feet));coords.append(d.body('pelvis').xpos.copy())
        d.ctrl[:]=.5+.5*cmd
        for k in range(24):
            if save and alive%40==0:tape.append(np.r_[d.qpos,d.qvel,d.act])
            rows=force_step(e,'14',z);alive+=1
            e.integral+=float(d.act@d.act)*DT
            gap=clear(d.qpos);lim=min(lim,gap)
            if gap< -1.e-8 and first is None:first=alive
            if save:timeline.append([d.qpos[12],d.qpos[29],gap])
            e.fell=bool(d.qpos[e.height]<.7)
            if e.fell:break
        if rows:e.previous_request[:]=0.;e.previous_force[:]=[rows[s]['total_N'] for s in SIDE]
        advance(e)
        if not np.isfinite(d.qvel).all() or d.warning.number.any():raise ArithmeticError('CEM divergence')
        on=vertical(m,d,feet)>=20;contact+=int(on.any())
        flight=0 if on.any() else flight+1;maxflight=max(maxflight,flight)
        cur=np.array([d.site(s+'_heel_btm').xpos.copy() for s in 'rl'])
        slip=np.minimum(1,np.linalg.norm(cur[:,:2]-last[:,:2],axis=1)*50)@on.astype(float);last=cur
        h=d.qpos[e.height];vx=d.qvel[e.x]
        penalty+=float(6*max(0,.85-h)**2+2*(e.prev_y-e.y0)**2+.3*min(e.vy**2,1)+.08*min((vx-.9)**2,4)+.05*slip+.5*np.mean((cmd-pi)**2)+100*max(0.,.022-gap)**2)
        if e.fell:break
    dx=float(d.qpos[e.x]-e.x0);dy=float(e.prev_y-e.y0);vx=dx/d.time
    loss=penalty/e.tick+2*(vx-.9)**2+dy**2+.45*e.vy**2+5*max(0,.86-d.qpos[e.height])**2+.2*max(0,maxflight-2)
    loss+=int(e.fell)*(200+200*(1-e.tick/tail))+int(first is not None)*(80+80*(-lim)+20*(1-(first or 0)/24/tail))+10*(1-contact/e.tick)
    rec=dict(index=i,mode=mode,policy=sha(path) if save else None,loss=float(loss),ticks=e.tick,steps=alive,fall=e.fell,first=first,margin=lim,dx=dx,dy=dy,speed=vx,elapsed=d.time,contact=contact,flight=maxflight,frames=n,seconds=time.monotonic()-t0)
    rec['valid']=bool(not e.fell and first is None and e.tick>=500 and maxflight<=5 and .65<=vx<=1.2 and abs(dy)<=1)
    if save:
        folder=Path(save);folder.mkdir(parents=True,exist_ok=True)
        p=folder/f'{i:02}.npz'
        compressed(p,obs=x,action=a,baseline=u,qpos=q,qvel=v,act=act,grf=grf,pelvis=coords,render=tape,physics=timeline,coeff=params,residual=delta)
        rec.update(archive=sha(p),control=arr(np.array(a)),split='train',state=arr(e.bank['state'][i]),shape='excitation = .5 + .5 * clipped action',handoff_s=n/HZ)
        put(p.with_suffix('.json'),rec)
    return rec
def search(j,root,round_idx=0,mode='bare',path=T/'latest.npz'):
    check();allow('R1_recovery')
    hard=j['hard'];extra=list(dict.fromkeys(j['matched'].values()))
    assert not (set(extra+hard)&set(j['invalid'])) and all(0<=i<96 for i in extra+hard)
    tasks=hard+extra;root=Path(root);root.mkdir(parents=True,exist_ok=True)
    if (root/'summary.json').exists():return
    meta=dict(parent=sha(path),seed=P['seed']+round_idx,hard=hard,controls=extra,invalid=j['invalid'],mode=mode,round=round_idx,population=64,elite=8,iterations=4,split='train',time=time.time())
    put(root/'config.json',meta)
    meter=Meter('R1_recovery');cost=0;ok=[];diagnostics=[]
    with concurrent.futures.ProcessPoolExecutor(meter.workers,mp_context=multiprocessing.get_context('fork')) as pool:
        for i in tasks:
            check();done=root/f'proof-{i:02}.json'
            if done.exists():
                r=read(done);cost+=r['steps'];diagnostics.append(r)
                if r['accepted']:ok.append(i)
                continue
            spent=0;trials=[];accepted=False;rng=np.random.default_rng([meta['seed'],i])
            for length in ([25,50,100] if round_idx==0 else [50,100,150]):
                knots=max(2,round(length/(10 if round_idx else 14)));k=12 if round_idx==0 else 26
                mean=np.zeros((knots,k));std=np.full_like(mean,.20+min(.04*round_idx,.16))
                best=None;score=1.e30
                for it in range(4):
                    check()
                    samples=rng.normal(size=(64,knots,k))*std+mean;samples[0]=mean
                    if best is not None:samples[1]=best
                    jobs=[(i,mode,a,length,length,path,False) for a in samples]
                    batch=list(pool.map(branch,jobs))
                    indices=np.argsort([r['loss'] for r in batch]);elite=samples[indices[:8]]
                    if batch[indices[0]]['loss']<score:best=elite[0].copy();score=batch[indices[0]]['loss']
                    mean=.25*mean+.75*elite.mean(0);std=np.maximum(.035,.3*std+.7*elite.std(0))
                    spent+=sum(r['steps'] for r in batch);meter.units+=sum(r['ticks'] for r in batch);meter.record('CEM rollouts')
                    record=dict(i=i,length=length,it=it,steps=spent,loss=score,clean=sum(not r['fall'] and r['first'] is None for r in batch),best=batch[indices[0]])
                    trials.append(record)
                    compressed(root/'rounds'/f'{i}_{length}_{it}.npz',parameters=samples,loss=[r['loss'] for r in batch],fall=[r['fall'] for r in batch],first=[r['first'] or -1 for r in batch],physical=[r['steps'] for r in batch])
                    put(LOG/'cem-live.json',dict(at=time.time(),lease=time.time()+300,completed=len(diagnostics),accepted=ok,last=record))
                candidates=[best,mean,*elite[:6]]
                jobs=[(i,mode,a,length,500,path,False) for a in candidates]
                batch=list(pool.map(branch,jobs));spent+=sum(r['steps'] for r in batch);meter.units+=sum(r['ticks'] for r in batch)
                pick=min(range(len(batch)),key=lambda b:(not batch[b]['valid'],batch[b]['loss']))
                outcome=batch[pick]
                if outcome['valid'] or length>=100 and length==jobs[0][3]:
                    dst=root/('teachers' if outcome['valid'] else 'failure-'+str(length))
                    replay=pool.submit(branch,(*jobs[pick][:-1],dst)).result();spent+=replay['steps'];meter.units+=replay['ticks']
                    for key in ('valid','loss','steps','dx','dy','first','margin'):assert replay[key]==outcome[key]
                    if replay['valid']:
                        accepted=True;ok.append(i);break
            r=dict(index=i,hard=i in hard,accepted=accepted,steps=spent,last=outcome,search=trials)
            put(done,r);diagnostics.append(r);cost+=spent
    meter.record('CEM complete',True)
    put(root/'summary.json',dict(meta=meta,accepted=ok,difficult=sorted(set(hard)&set(ok)),control_success=sorted(set(extra)&set(ok)),unsolved=sorted(set(hard)-set(ok)),physical_steps=cost,ended=time.time()))
if __name__=='__main__':
    with lock(WORK/'search.lock'):
        assert H=='A' and read(OUT/'smoke/PASS.json')['resume_exact']
        search(read(OUT/'R1_audit/summary.json'),OUT/'R1_search')
