"""Training-only objectives. No phase, target or future signal enters either network."""
from basis import *
from replay import advance
from collections import deque
def init_lane(l):
    l.feet=foot_ids(l.e.m);l.heels=[l.e.m.site(s+'_heel_btm').id for s in 'rl']
    l.toes=[l.e.m.site(s+'_toe_btm').id for s in 'rl']
    e=l.e;m=e.m
    l.leg=[sum(np.linalg.norm(e.d.xanchor[m.joint(x+'_'+s).id]-e.d.xanchor[m.joint(y+'_'+s).id]) for x,y in [('hip_flexion','knee_angle'),('knee_angle','ankle_angle')]) for s in 'rl']
    assert min(l.leg)>.55 and max(l.leg)<1.2
def reset_lane(l):
    e=l.e;d=e.d
    l.memory=dict(last=np.array([-1,-1]),period=l.period.copy(),contact=vertical(e.m,d,l.feet)>=20,
          count=np.zeros(2,int),stance=np.zeros(2,int),swing=np.zeros(2,int),cadence=np.zeros(2),step=np.zeros(2),duty=np.zeros(2),
          heel=d.site_xpos[l.heels].copy(),toe=d.site_xpos[l.toes].copy(),prev_side=-1,history=deque(maxlen=90),penalties=np.zeros(10))
def integrate(l,a,cmd):
    e=l.e
    if e.suit is None:
        e.step(a,cmd)
        return
    assert not e.fell and not cmd.any() and not e.other_forces.any()
    d=e.d;d.ctrl[:]=.5+.5*np.clip(a,-1,1)
    for _ in range(24):
        rows=force_step(e,'14',cmd)
        e.integral+=float(d.act@d.act)*DT;e.fell=bool(d.qpos[e.height]<.7)
        if e.fell:break
    e.previous_request[:]=cmd;e.previous_force[:]=[rows[s]['total_N'] for s in SIDE];advance(e)
    assert np.isfinite(d.qvel).all() and not np.any(d.warning.number) and (e.fell or abs(d.time-e.tick/HZ)<1e-7)
NAMES=['loading_knee','joint','vertical','rhythm','step','duty','slip','landing','alternation','near_limit']
def shaping(l):
    e=l.e;d=e.d;z=l.memory;t=e.tick;r=l.reference;c=l.c;cfg=c['reward']
    force=vertical(e.m,d,l.feet);raw=force>=20
    z['count']=np.where(raw!=z['contact'],z['count']+1,0)
    swap=z['count']>=2;z['contact'][swap]=raw[swap];z['count'][swap]=0
    heel=d.site_xpos[l.heels].copy();toe=d.site_xpos[l.toes].copy()
    heelv=(heel-z['heel'])*50;toev=(toe-z['toe'])*50
    z['heel']=heel;z['toe']=toe
    repeat=0
    for j in np.flatnonzero(swap&raw):
        a=z['last'][j];delta=t-a
        if z['prev_side']==j:repeat+=1
        z['prev_side']=int(j)
        if a>=0:
            z['cadence'][j]=(120*50/delta-r['scalars'][j,0])/P['tol'][4]
            z['duty'][j]=(z['stance'][j]/delta-r['scalars'][j,2])/P['tol'][6]
            if .55*50<=delta<=1.8*50:z['period'][j]=delta
        z['step'][j]=((heel[j,0]-heel[1-j,0])/l.leg[j]-r['scalars'][j,1])/P['tol'][5]
        z['last'][j]=t;z['stance'][j]=0
    z['stance']+=z['contact']
    z['swing']=np.where(z['contact'],0,z['swing']+1)
    seen=z['last']>=0
    phase=np.where(seen,(t-z['last'])/z['period'],0.)
    ix=np.rint(np.clip(phase,0,1)*100).astype(int)
    target_curve=l.curve[np.arange(2),:,ix]
    a=np.degrees(d.qpos[[6,11,12,23,28,29]].reshape(2,3))*[1,-1,1]
    diff=(a-target_curve[:,:3])/P['tol'][:3]
    grf=(force/e.mg-target_curve[:,3])/P['tol'][3]
    window=seen&(phase<=.2)
    weighted=np.where((phase>=cfg.get('focus',0))&(phase<cfg.get('focus',0)+.15),cfg.get('gain',1.),1.)
    # Bounded smooth losses share the original per-second reward units.
    def rho(x):return np.minimum(np.sqrt(1+x*x)-1,5)
    slip=np.minimum(np.linalg.norm(heelv[:,:2],axis=1),np.linalg.norm(toev[:,:2],axis=1))
    landing=(heel[:,2]<.08)&(heelv[:,2]<0)&(~z['contact'])
    costs=np.array([np.sum(rho(diff[:,1])*window),np.mean(rho(diff)*seen[:,None]),
       np.mean(rho(grf)*seen*weighted),np.mean(rho(z['cadence'])),np.mean(rho(z['step'])),np.mean(rho(z['duty'])),
       np.mean(rho(slip/.18)*z['contact']),np.mean(landing*rho(heelv[:,2]/.6)),repeat*15.,np.mean(rho(np.maximum(0,a[:,2]-15)/2))])
    z['penalties']+=costs
    return -float(costs@np.asarray(cfg['weights']))/HZ
