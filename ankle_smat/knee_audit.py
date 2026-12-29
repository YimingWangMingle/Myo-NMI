"""Replay saved A1 poses to separate the 26 muscle contributions at the knee.
Use only the instantaneous muscle generalized force. No external or constraint force is attributed to a muscle.
"""
from evaluate import *
from resources import pressure
KNEES=[11,28]
NAMES=['hamstrings','bifemsh','rectfem','vasti','gastroc']
CHANNELS=[2,3,8,9,10]
def unpack(m,d,workspace):
    mj.mju_sparse2dense(workspace,d.actuator_moment,d.moment_rownnz,d.moment_rowadr,d.moment_colind)
    return d.actuator_force[:,None]*workspace[:,KNEES]
@functools.lru_cache(None)
def setup(mode):
    b=clean_bank()
    e=environment(mode,b)
    m=e.m
    assert m.nu==26 and m.nv==60 and [m.joint('knee_angle_'+s).dofadr[0] for s in 'rl']==KNEES
    assert [m.actuator(13*j+i).name for j,s in enumerate('rl') for i in CHANNELS]==[n+'_'+s for s in 'rl' for n in NAMES]
    return e
def average(value,mask):
    return np.mean(value[mask],axis=0) if mask.any() else None
def summarize(samples,act,knee,hit,on,grf,heel):
    total=samples.sum(axis=1)
    ext=np.maximum(samples,0).sum(axis=1);flex=-np.minimum(samples,0).sum(axis=1)
    t=np.arange(len(knee));result={}
    for name,a,b in [('early',0,10),('steady',10,90)]:
        idx=np.flatnonzero(hit&(t>=a*HZ+5)&(t+5<=b*HZ)&(t+5<len(knee)))
        # Require the same complete peri-contact window on each event.
        if not len(idx):result[name]=dict(events=0);continue
        before=idx[:,None]+np.arange(-5,0);after=idx[:,None]+np.arange(6)
        metrics=dict(events=len(idx),per_event_offset_ms=list(range(-100,120,20)))
        full=idx[:,None]+np.arange(-5,6)
        for key,x in [('knee_flexion_deg',knee),('total_extension_Nm',total),('extensor_Nm',ext),
                      ('flexor_magnitude_Nm',flex),('vGRF_BW',grf),('heel_z_m',heel),
                      ('activated',act),('individual_Nm',samples)]:
            metrics[key]=dict(before=x[before].mean(axis=(0,1)),after=x[after].mean(axis=(0,1)),
                              timecourse=x[full].mean(axis=0))
        loaded=(t>=a*HZ)&(t<b*HZ)&on
        metrics['full_support_net_Nm']=average(total,loaded)
        metrics['full_support_knee_deg']=average(knee,loaded)
        result[name]=metrics
    return result
def one(folder,i,role):
    path=folder/'90'/f'{i:02}.npz'
    j=read(path.with_suffix('.json'));gate=read(folder/'gate.json')
    assert j['index']==i and j['group']=='dev' and gate['protocol']==sha(HERE/'protocol.yaml')
    assert j['policy']==gate['weights'] and j['trajectory']==sha(path)
    assert gate['input_speed']==.9 and gate['mode'] in ('bare','mass','passive')
    e=setup(gate['mode']);e.reset(i)
    m,d=e.m,e.d
    work=np.zeros((m.nu,m.nv))
    with np.load(path) as z:
        q,v,t,act,action,hit,on,F,xyz=[z[k] for k in ('qpos','qvel','time','act','action','hit','on','vgrf_N','points')]
    np.testing.assert_array_equal(q[0],d.qpos)
    np.testing.assert_array_equal(act[0],d.act)
    moment=np.empty((len(t),m.nu,2));maxerr=0.
    for k in range(len(t)):
        d.time=t[k];d.qpos[:]=q[k];d.qvel[:]=v[k];d.act[:]=act[k]
        if k: d.ctrl[:]=.5+.5*np.clip(action[k-1],-1,1)
        mj.mj_forward(m,d)
        moment[k]=unpack(m,d,work)
        err=float(np.max(abs(moment[k].sum(axis=0)-d.qfrc_actuator[KNEES])))
        if not np.isfinite(err) or err>1.e-8:raise ValueError('generalized force closure')
        maxerr=max(err,maxerr)
    data=[]
    for side in (0,1):
        ch=np.array(CHANNELS)+13*side
        residual=np.delete(moment[:,:,side],ch,axis=1)
        if abs(residual).max()>1.e-8:raise ValueError('unexpected knee pathway')
        data.append(summarize(moment[:,ch,side],act[:,ch],-np.degrees(q[:,KNEES[side]]),hit[:,side],
                    on[:,side],F[:,side]/e.mg,xyz[:,4+5*side,2]))
    return dict(protocol=gate['protocol'],role=role,job=folder.name,index=i,mode=gate['mode'],init=j['init_hash'],
           weights=gate['weights'],trajectory=j['trajectory'],code=sha(__file__),version=P['version'],seed=5601 if not folder.name.startswith('baseline') else 'H1',
           tick_count=len(t),duration=t[-1],strict=j['strict'],fall=j['fall'],complete=j['nsub']==108000,activation_order=NAMES,
           maxerr_Nm=maxerr,positive_direction='extension',source='saved kinematics and true activation, instantaneous forward dynamics',
           includes='muscle active and passive terms only',selection=False,by_side=dict(zip(SIDES,data)))
def worker(task):
    folder,index,out=task
    lease(180)
    if out.exists():return 0
    proof=one(folder,index,H)
    put(out,proof)
    return proof['tick_count']
def schedule(q):
    names=[f"baseline-{'bare' if H=='A' else 'passive'}-0.9"]
    names+=[r['id'] for r in q['jobs'] if r.get('improved')]
    seen=set()
    for name in reversed(names):
        path=SH/name
        gate=read(path/'gate.json')
        token=(gate['weights'],gate['mode'])
        if token in seen:continue
        seen.add(token)
        for i in range(24):
            out=STAGE/'support'/H/'knee'/name/f'{i:02}.json'
            if not out.exists():yield path,i,out
def low():
    os.nice(15)
    if hasattr(os,'SCHED_IDLE'):
        try:os.sched_setscheduler(0,os.SCHED_IDLE,os.sched_param(0))
        except OSError:pass
def run():
    from complete_probes import recent
    preflight();field();lease(600)
    cap=capacity()['workers'];active={};count=0;previous=0;quota=0;todo=[]
    log=STAGE/'logs'/f'knee-{H}.jsonl'
    with ProcessPoolExecutor(cap,initializer=low) as pool:
        while True:
            lease(180)
            for future in list(active):
                if future.done():
                    count+=future.result()
                    del active[future]
            now=time.time()
            if now-previous>55:
                hist=recent('landing')
                if hist and hist['time']>previous:
                    q=read(STAGE/'manifest'/H/'queue.json')
                    if q['complete']:return
                    rate=hist['utilization']
                    if rate<.95 and rate>=0:quota=cap
                    if rate>.99:quota=max(0,quota-1)
                    if hist['free_MiB']<3000 or q['needs_audit']:quota=0
                    todo=list(schedule(q));previous=hist['time']
                    rec=dict(source=previous,at=now,fraction=rate,remaining=len(todo),workers=min(len(todo),quota),
                             policy='idle scheduling, diagnostic only',frames=count)
                    with log.open('a') as f:f.write(json.dumps(rec)+'\n')
            if now-previous<130 and todo and len(active)<quota:
                try:joint=read(ROOT/'ops/cluster.json')
                except FileNotFoundError:joint=None
                if joint and joint['both'] and 0<=now-joint['at']<180 and joint['free_min']>=8 and joint['remaining']>600 and pressure()['free_MiB']>2600:
                    while todo and len(active)<quota:
                        x=todo.pop(0)
                        if x in active.values() or x[2].exists():continue
                        active[pool.submit(worker,x)]=x
            time.sleep(.3 if active else 4)
if __name__=='__main__':
    with lock(ROOT/'ops/locks/knee-audit'):run()
