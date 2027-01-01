"""Train-bank intervention probes. The current and previous contact are the only timing signals."""
from host_gate import require_worker
require_worker()
from hold_probe import *
from support_profile import cycle_signals
def envelopes():
    return [(0,0.,0,0,0)]+[(j,amp,start,end,mode) for j,amp in [(0,1.),(1,1.45),(2,.94),(4,1.18),(5,1.32),(6,.8),(10,.59),(11,.60)]
        for start,end,mode in [(1,18,0),(-3,19,1)]]
def clocked(f,onset,period,clock,settings):
    # Use exactly two consecutive samples to identify a new contact. Do not use a future landing.
    assert len(f)>=1
    t=len(f)-1
    if t:hit=events(np.asarray(f))[1][-1]
    else:hit=np.array([False,False])
    for i in np.flatnonzero(hit):
        old=onset[i]
        if old>=0 and 40<=t-old<79:period[i]=.7*period[i]+.3*(t-old)
        onset[i]=t
    if settings[4]:
        for j in [0,1]:
            past=onset[1-j]
            if past>onset[j] and 0<=past and t-past>period[1-j]*.5-6:
                clock[j]=t-past-.5*period[1-j]
            elif onset[j]>=0:clock[j]=t-onset[j]
    else:
        clock[:]=np.where(onset>=0,t-onset,200.)
    return clock
def label(clock,settings):
    group,amp,a,b,mode=settings
    width=3.
    gate=np.clip(np.minimum(clock-a+2,b-clock+2)/width,0,1)
    signal=np.zeros((2,13))
    for j,value in GROUPS_HOLD[group].items():signal[:,j]=value*gate*amp*2
    return signal.flatten()
def sustained_trial(job):
    i,n,w,settings,record=job
    w=align(w);e=sim();restore(e,i)
    assert e.bank is bank('train') and e.suit is None and i in read('queue/stride.json')['normal'] and clear(e.d.qpos)>=-1.e-8
    m=e.m;d=e.d;feet=foot_ids(m);act=load()[1].actor
    leg=SimpleNamespace(e=e);init_lane(leg)
    gap=clear(d.qpos);f=[];q=[];base=[];action=[];heel=[];x=[];clock=[]
    onset=np.full(2,-1,int);period=np.full(2,58.);counter=np.full(2,200.)
    for t in range(n):
        f.append(vertical(m,d,feet))
        clock.append(clocked(f,onset,period,counter,settings).copy())
        q.append(d.qpos.copy());heel.append(d.site_xpos[leg.heels].copy())
        o=obs(e);x.append(o);a=act(w,o)
        cmd=np.clip(a+label(counter,settings).astype(a.dtype),-1.,1.)
        action.append(cmd);base.append(a)
        checked_step(e,cmd);gap=min(gap,e.min_gap)
        if e.fell or gap< -1.e-8:break
    z=dict(obs=np.array(x),force=np.array(f),qpos=np.array(q),heel=np.array(heel),action=np.array(action),base=np.array(base),clock=np.array(clock))
    angles=z['qpos'][:,[6,11,12,23,28,29]].reshape(-1,2,3)
    a=features(np.degrees(angles)*[1,-1,1],z['force'],z['heel'],leg.leg,e.mg/9.81,(1.,d.time))
    good=bool(a is not None and not e.fell and gap>=-1.e-8 and len(f)==n)
    row=dict(i=i,steps=len(f),physical=round(d.time/DT),split='train',ok=good,fall=e.fell,gap=gap,speed=(d.qpos[e.x]-e.x0)/d.time,drift=e.prev_y-e.y0,
        err=error(a,desired())[1] if good else None,bend=a['curves'][:,1,6:32].mean(1) if good else None)
    return row,z if record else None
def compare(name):
    assert require_worker() in ('A','B')
    p=Path('servers',name[6],'output/candidates',name,'latest.npz');w=weights(p)
    ids=read('queue/stride.json')['normal'][:4];cases=envelopes()
    with concurrent.futures.ProcessPoolExecutor(5,mp_context=multiprocessing.get_context('fork'),initializer=init_worker) as pool:
        data=list(pool.map(sustained_trial,[(i,259,w,params,False) for params in cases for i in ids]))
    put(f'logs/steady-{name}.json',dict(split='train',method='offline diagnosis only',model=sha(p),code=sha('src/stance_teacher.py'),ids=ids,conditions=cases,
       rows=[r for r,z in data],physical=sum(r['physical'] for r,z in data)))
    print(name)
    for k,params in enumerate(cases):
        rows=[r for r,z in data[4*k:4*k+4] if r['ok']]
        if rows:print(k,params,len(rows),np.round(np.mean([[*np.array(r['err'])[[1,3]],min(r['bend']),r['speed'],r['drift']] for r in rows],0),3))
if __name__=='__main__':
    for name in sys.argv[1:]:compare(name)
