"""R1 initialization audit and R2 unassisted momentum control. Train bank only."""
from host_gate import require_worker
require_worker()
from tasks import *
from replay import advance
from gait import lowpass,RULE
from functools import lru_cache
FROZEN=weights(T/'latest.npz')
@lru_cache(None)
def sim(mode='bare'):
    e=make(mode,'train')
    assert e.bank is bank('train')
    return e
def point(e,feet):
    m,d=e.m,e.d
    f=vertical(m,d,feet)
    mj.mj_subtreeVel(m,d)
    heel=np.array([d.site(s+'_heel_btm').xpos.copy() for s in 'rl'])
    com=d.subtree_com[0].copy()
    support=heel[int(np.argmax(f))]
    return dict(obs=obs(e),q=d.qpos.copy(),v=d.qvel.copy(),activation=d.act.copy(),force=f,sensor=d.sensordata[e.si].reshape(2,2).sum(0),heel=heel,com=com,com_v=d.subtree_linvel[0].copy(),support=com-support,
        filtered=np.array([e.vy,e.prev_y-e.y0]),depth=min([c.dist for c in d.contact]+[0.]),act_ctrl=float(np.linalg.norm(d.act-d.ctrl)))
def clear(q):
    return min(q[12]+1.134,q[29]+1.134,.349-q[12],.349-q[29])
def replay_train(job):
    cid,i,label,policy,sec=job
    assert cid in (2,3,5) and 0<=i<96
    a=OUT/label;out=a/f'{i:02}.json'
    if out.exists():
        r=read(out);assert sha(policy)==r['policy'] and r['archive']==sha(out.with_suffix('.npz'))
        return r
    e=sim(C[cid]);e.reset(i);m,d=e.m,e.d;feet=foot_ids(m);demo=load()[1];w=weights(policy)
    first=None;initial=clear(d.qpos);minimum=initial;start=time.monotonic();n=0
    series=[];tape=[];action=[];grids=[];zero_cmd=np.zeros(2);trace=[]
    footset={m.geom(k).id:k for k in ['terrain','ground-plane']}
    other=0.;g0=None;g1=None;model_mass=m.body_mass.sum()
    for frame in range(int(sec*50)+1):
        z=point(e,feet);series.append(z)
        if frame==500:g0=z['com_v'][2]
        if frame==sec*50 or e.fell:break
        x=demo.actor(w,z['obs']);action.append(x)
        d.ctrl[:]=.5+.5*np.clip(x,-1,1)
        for k in range(24):
            if n%40==0:tape.append(np.r_[d.qpos,d.qvel,d.act])
            rows=force_step(e,'14',zero_cmd)
            n+=1;g=clear(d.qpos);minimum=min(g,minimum)
            if first is None and g< -1e-8:first=n
            e.fell=bool(d.qpos[e.height]<.7)
            trace.append((d.qpos[12],d.qpos[29],d.qpos[e.height],g))
            if frame>=500:
                gr=np.zeros((2,2));wrench=np.zeros(6)
                for idx,ct in enumerate(d.contact):
                    b,c=map(int,ct.geom)
                    if b in footset and c in feet:side,grid,sign=feet[c],b,1.
                    elif c in footset and b in feet:side,grid,sign=feet[b],c,-1.
                    else:continue
                    mj.mj_contactForce(m,d,idx,wrench)
                    gr[side,int(footset[grid]=='ground-plane')]+=sign*(ct.frame[2::3]@wrench[:3])
                v=vertical(m,d,feet)
                if np.max(abs(gr.sum(1)-v))>1e-6:raise AssertionError('missing ground')
                grids.append(gr)
            if e.fell:break
        if rows:e.previous_request[:]=0.;e.previous_force[:]=[rows[s]['total_N'] for s in SIDE]
        advance(e)
        assert np.isfinite(d.qvel).all() and not d.warning.number.any()
    array={k:np.array([t[k] for t in series]) for k in series[0]}
    array.update(action=np.array(action),render=np.array(tape),physical=np.array(trace),ground=np.array(grids))
    compressed(out.with_suffix('.npz'),**array)
    r=dict(index=i,policy=sha(policy),split='train',mode=C[cid],phase=float(e.bank['fraction'][i]),init=initial,legal=initial>=-1e-8,
        first_violation=0 if initial< -1e-8 else first,minimum=minimum,fall=e.fell,ticks=e.tick,nsub=n,end=d.time,dx=d.qpos[e.x]-e.x0,dy=e.prev_y-e.y0,archive=sha(out.with_suffix('.npz')),
        wall=time.monotonic()-start,init_filter=series[0]['filtered'],penetration=series[0]['depth'],support=series[0]['support'],v=series[0]['com_v'],
        act_ctrl=series[0]['act_ctrl'],initial_obs60_max=float(abs(e.bank['obs'][i,:60]-series[0]['obs'][:60]).max()),peak_v=float(abs(array['v']).max()))
    slices=[]
    for beg,end in [(0,120),(0,2400),(2400,6000)]:
        y=array['physical'][beg:end]
        if len(y):slices.append(dict(window=[beg,end],min_margin=y[:,3].min(),min_height=y[:,2].min(),fall=bool(e.fell and beg<n<=end)))
    r['windows']=slices
    if grids:
        g1=series[-1]['com_v'][2];dp=(g1-g0)*model_mass
        impulse=array['ground'].sum()*DT
        gravity=model_mass*9.81*len(grids)*DT
        r['momentum']=dict(terrain_plane_Ns=array['ground'].sum((0,1))*DT,external=impulse-gravity,dp=dp,residual=impulse-gravity-dp,relative=abs(impulse-gravity-dp)/gravity)
    put(out,r)
    return r
def audit(which):
    assert which in ('R1','R2')
    check()
    tag=which+'_audit'
    n=capacity()['workers']
    sec=5 if which=='R1' else 30
    indices=range(96) if which=='R1' else range(0,96,3)
    m=Meter(tag)
    rows=[]
    with concurrent.futures.ProcessPoolExecutor(n,mp_context=multiprocessing.get_context('fork')) as ex:
        active=[ex.submit(replay_train,(2,i,tag,T/'latest.npz',sec)) for i in indices]
        for f in concurrent.futures.as_completed(active):
            r=f.result();rows.append(r);m.units+=r['ticks'];m.record('training-bank audit')
            put(LOG/(which+'-audit-progress.json'),dict(complete=len(rows),time=time.time()))
    m.record('audit complete',True)
    rows.sort(key=lambda r:r['index'])
    invalid=[r['index'] for r in rows if not r['legal']]
    hard=[r['index'] for r in rows if r['legal'] and (r['fall'] or r['first_violation'] is not None)]
    good=[r['index'] for r in rows if r['legal'] and r['index'] not in hard]
    angles=bank('train')['fraction']
    controls={str(i):min(good,key=lambda j:abs((angles[i]-angles[j]+.5)%1-.5)) for i in hard}
    stats=dict(n=len(rows),invalid=invalid,hard=hard,normal=good,matched=controls,
        early=[r['index'] for r in rows if r['legal'] and r['fall'] and r['end']<=5],steps=sum(r['ticks'] for r in rows),
        timing={'before':invalid,'within100ms':[r['index'] for r in rows if r['legal'] and (r['first_violation'] or 99999)<=120]})
    if which=='R2':stats.update(wave=wave(rows))
    table(OUT/tag/'audit.csv',rows);put(OUT/tag/'summary.json',stats);print(which,'audited',len(rows),len(invalid),len(hard))
def wave(rows):
    g=target();out=[];align=[];contacts=[];sim().reset(0)
    for r in rows:
        if r['fall'] or not r['legal'] or 'momentum' not in r:continue
        with np.load(OUT/'R2_audit'/('%02d.npz'%r['index'])) as z:
            f=z['force'];sensor=z['sensor'];on,hit=events(f)
            q=np.degrees(z['q'][:,[6,11,12,23,28,29]].reshape(-1,2,3))*[1,-1,1]
            vf=lowpass(f,15)/sim().mg;v=np.gradient(z['heel'],axis=0)*HZ
            for j in range(2):
                hits=np.flatnonzero(hit[:,j]&(np.arange(len(f))>=500))
                for a,b in zip(hits[:-1],hits[1:]):
                    if not .5<=(b-a)/50<=1.8:continue
                    x=np.interp(np.linspace(a,b,101),np.arange(a,b+1),vf[a:b+1,j])
                    out.append((j,x));align.append([r['index'],j,a,(b-a)/50,on[a:b,j].mean(),x.max(),x[:15].max(),x[30:60].max()])
                    for t in range(a-5,min(a+11,len(f))):
                        contacts.append([r['index'],j,a,(t-a)*20,q[t,j,1],-np.degrees(z['v'][t,[11,28][j]]),v[t,j,2],f[t,j],sensor[t,j],*z['activation'][t,13*j:13*j+13]])
    if not out:raise ValueError('no steady strides')
    d=OUT/'R2_audit'
    compressed(d/'events.npz',samples=np.asarray(contacts),cycles=np.asarray(align),fields=np.array(['train','side','hit','ms','knee_deg','knee_deg_s','heel_m_s','vgrf_N','sensor_N']+[f'act{k}' for k in range(13)]))
    avg=np.stack([np.mean([x for s,x in out if s==j],axis=0) for j in range(2)])
    diff=(avg-g['curves'][:,3])**2
    # Phase shifts for diagnosis only, excluded from scores and training targets.
    errors={str(k):np.sqrt(np.mean((np.roll(avg,k,axis=1)-g['curves'][:,3])**2,1)) for k in range(-5,6)}
    return dict(n=len(out),curve=avg,phases={str(k):diff[:,k:l].sum(1)/diff.sum(1) for k,l in [(0,15),(15,40),(40,65),(65,101)]},
      stance=np.mean(np.array(align)[:,4]),period=np.mean(np.array(align)[:,3]),shifts=errors,reference=RULE,
      max_impulse_residual=max(r['momentum']['relative'] for r in rows if 'momentum' in r),target_cadence=g['scalars'][:,0],
      trained_speed=read(T/'config.json')['input_speed'],legacy_channel_replaced=bool(obs(sim())[64]==np.float32(.9)))
if __name__=='__main__':
    with lock(WORK/'audit.lock'):audit(sys.argv[1])
