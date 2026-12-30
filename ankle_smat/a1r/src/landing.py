"""Closed-loop search of load acceptance at genuine TRAIN foot strikes, then unassisted handoff."""
from recovery import *
from adapt import integrate
from types import SimpleNamespace
from gait import lowpass
def choose_events():
    d=OUT/'R2_audit';s=read(d/'summary.json')
    candidates=[]
    for idx in s['normal']:
        p=d/f'{idx:02}.npz';r=read(p.with_suffix('.json'))
        if not r['legal'] or r['fall'] or r['first_violation'] is not None:continue
        with np.load(p) as z:
            hits=events(z['force'])[1]
            for j in (0,1):
                after=np.flatnonzero(hits[:,j]&(np.arange(len(hits))>=10)&(np.arange(len(hits))<100))
                if not len(after):continue
                k=int(after[0]);candidates.append((idx,j,k))
    return sorted(candidates,key=lambda x:(x[0],x[1]))
def snap(e):
    state=np.empty(mj.mj_stateSize(e.m,KEY));mj.mj_getState(e.m,e.d,state,KEY)
    return state,{k:copy.deepcopy(getattr(e,k)) for k in ['tick','fell','prev_y','vy','y0','x0','integral','previous_request','previous_force','other_forces']},obs(e)
def rewind(e,s):
    m,d=e.m,e.d
    state,atts,x=s
    mj.mj_resetData(m,d);mj.mj_setState(m,d,state,KEY)
    for k,v in atts.items():setattr(e,k,copy.deepcopy(v))
    mj.mj_forward(m,d);mj.mj_setState(m,d,state,KEY)
    np.testing.assert_allclose(obs(e),x,rtol=0,atol=1.e-7)
@lru_cache(None)
def initial(i,k,path):
    e=sim();e.reset(i);w=policy_at(path);f=load()[1].actor
    assert e.bank is bank('train') and clear(e.d.qpos)>=-1.e-8
    for _ in range(k-9):
        a=f(w,obs(e));checked_step(e,a)
        if e.fell or e.min_gap< -1.e-8:raise ValueError('illegal prefix')
    return snap(e)
def checked_step(e,a):
    m,d=e.m,e.d;assert not e.suit and not e.other_forces.any()
    d.ctrl[:]=.5+.5*np.clip(a,-1,1)
    e.min_gap=clear(d.qpos)
    for _ in range(24):
        d.qfrc_applied[:]=0;mj.mj_step(m,d);e.integral+=float(d.act@d.act)*DT
        e.min_gap=min(e.min_gap,clear(d.qpos))
        e.fell=bool(d.qpos[e.height]<.70)
        if e.fell:break
    advance(e)
    if not np.isfinite(d.qvel).all() or d.warning.number.any():raise ArithmeticError(e.tick)
def synergies(q,j):
    # time knots in the last swing and first 300 ms of stance. Excitation residuals only.
    wave=np.zeros((5,26));s=13*j
    for i,m in enumerate((2,3,8,9,10,11,12,4)):wave[:4,s+m]=q[:,i]
    for i,m in enumerate((6,7,10,11)):wave[:4,13-s+m]=q[:,8+i]
    return np.array([np.interp(np.arange(26),[0,6,11,18,25],w) for w in wave.T]).T
@lru_cache(None)
def desired():return target()
def trial(job):
    (i,j,k),param,path,tail,save=job
    e=sim();m,d=e.m,e.d;rewind(e,initial(i,k,path));feet=foot_ids(m)
    action=load()[1].actor;weights=policy_at(path);delta=synergies(param,j)
    tape=[];x=[];y=[];u=[];f=[];q=[];v=[];heels=[];gaps=[];errors=[];vx=[];support=[]
    h0=e.tick;ref=desired();first=None
    for n in range(tail-h0):
        o=obs(e);base=action(weights,o);a=np.clip(base+delta[n],-1,1) if n<26 else base
        if n<40 or save:
            x.append(o);y.append(a);u.append(base);q.append(d.qpos.copy());v.append(d.qvel.copy());f.append(vertical(m,d,feet))
            heels.append(d.site('rl'[j]+'_heel_btm').xpos.copy());vx.append([d.qvel[e.x],e.vy]);support.append(d.qpos[e.height])
        checked_step(e,a);gaps.append(e.min_gap)
        if e.min_gap< -1.e-8 and first is None:first=n
        if e.fell:break
    a=np.asarray(q);f=np.array(f);v=np.array(v)
    if len(q)<24:return dict(loss=500.+100*(1-len(q)/24),valid=False,ticks=e.tick-h0,fall=e.fell,components=[],end=d.time)
    hits=np.flatnonzero(events(f)[1][:,j]);hits=hits[(hits>=3)&(hits<=15)]
    legitimate=bool(len(hits));onset=int(hits[0]) if legitimate else 9
    window=np.arange(onset,min(onset+15,len(q)))
    angle=-np.degrees(a[window,[11,28][j]])
    expected=np.rint(np.arange(len(window))*100/(HZ*120/ref['scalars'][j,0])).astype(int)
    target_angle=ref['curves'][j,1,expected];target_force=ref['curves'][j,3,expected]
    ratio=lowpass(f[:,j],15)[window]/e.mg
    heel_v=np.gradient(np.asarray(heels)[:,2])*50
    components=np.array([np.sqrt(np.mean((ratio-target_force)**2)),np.sqrt(np.mean((angle-target_angle)**2)),
                np.max(f[window,j]/e.mg),abs(onset-9),abs(heel_v[onset-2]),np.mean(delta**2),np.min(support),angle[0]])
    dr=e.prev_y-e.y0;speed=(d.qpos[e.x]-e.x0)/d.time
    loss=float(2.8*components[0]+components[1]/9+.3*max(0,components[2]-1.25)+.035*components[3]+.25*components[4]+.7*components[5]+9*max(0,.84-components[6])**2+3*dr**2+.5*e.vy**2+(speed-.90)**2+30*max(0,.015-min(gaps))**2+20*(not legitimate)+100*(first is not None)+200*e.fell)
    valid=bool(legitimate and not e.fell and first is None and e.tick>=500 and abs(dr)<=1 and .65<=speed<=1.2)
    rec=dict(index=i,side=j,train_hit=k,model=sha(path) if save else '',prefix=h0,ticks=e.tick-h0,loss=loss,valid=valid,end=d.time,first=first,fall=e.fell,margin=min(gaps),speed=speed,drift=dr,components=components.tolist())
    if save:
        dest=Path(save);compressed(dest,obs=x,action=y,baseline=u,qpos=q,qvel=v,grf=f,gap=gaps,synergy=param,heel=heels,initial=initial(i,k,path)[0])
        rec.update(archive=sha(dest),split='train',state=arr(bank('train')['state'][i]),frames=26)
        put(dest.with_suffix('.json'),rec)
    return rec
def landing(limit=20):
    check();root=OUT/'R2_landing';root.mkdir(exist_ok=True)
    assert H=='B' and read(OUT/'smoke/PASS.json')['resume_exact']
    if (root/'summary.json').exists():return
    source=T/'latest.npz'
    todo=choose_events()[:limit];accepted=[];results=[];m=Meter('R2_landing')
    with concurrent.futures.ProcessPoolExecutor(m.workers,mp_context=multiprocessing.get_context('fork')) as ex:
        for pos,(i,j,k) in enumerate(todo):
            check()
            file=root/f'{i:02}-{j}.json'
            if file.exists():
                r=read(file);results.append(r)
                if r['accepted']:accepted.append(file.stem)
                continue
            mean=np.zeros((4,12));scale=np.full_like(mean,.24);rng=np.random.default_rng([142056,i,j])
            best=None;spent=0;ev=(i,j,k);stats=[]
            for n in range(4):
                z=rng.normal(size=(64,4,12))*scale+mean;z[0]=0;z[1]=mean
                if best is not None:z[2]=best
                out=list(ex.map(trial,[(ev,y,source,k+27,None) for y in z]))
                idx=np.argsort([o['loss'] for o in out]);best=z[idx[0]]
                elite=z[idx[:8]];mean=.25*mean+.75*elite.mean(0);scale=np.maximum(.035,.25*scale+.75*elite.std(0))
                stats.append(dict(base=out[0],best=out[idx[0]]));spent+=sum(o['ticks'] for o in out)
                compressed(root/'proposals'/f'{file.stem}-{n}.npz',params=z,loss=[o['loss'] for o in out],fall=[o['fall'] for o in out])
                m.units+=sum(o['ticks'] for o in out);m.record('forefoot and heel acceptance trials')
            baseline=out[0];handoff=list(ex.map(trial,[(ev,y,source,500,None) for y in elite]));spent+=sum(o['ticks'] for o in handoff)
            passed=[g for g,r in enumerate(handoff) if r['valid'] and r['components'][0]<.96*baseline['components'][0] and r['components'][1]<baseline['components'][1]]
            win=min(passed or range(8),key=lambda g:handoff[g]['loss']);dest=root/('accepted' if passed else 'rejected')/(file.stem+'.npz')
            proof=ex.submit(trial,(ev,elite[win],source,500,dest)).result()
            assert proof['valid']==handoff[win]['valid'] and proof['loss']==handoff[win]['loss']
            spent+=proof['ticks'];m.units+=proof['ticks']+sum(o['ticks'] for o in handoff)
            r=dict(accepted=bool(passed),proof=proof,baseline=baseline,steps=spent,search=stats,stem=file.stem)
            put(file,r);results.append(r)
            if passed:accepted.append(file.stem)
            put(LOG/'landing-live.json',dict(completed=pos+1,qualified=len(accepted),time=time.time()))
    m.record('landing complete',True)
    put(root/'summary.json',dict(parent=sha(source),proposals=len(todo),accepted=accepted,steps=sum(r['steps'] for r in results),seed=142056,condition='bare',split='train',not_for_selection=True,components=['force_rmse','knee_rmse','peak_force_bw','timing_frames','heel_speed','delta2','height','knee0']))
