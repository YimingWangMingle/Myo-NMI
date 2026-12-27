"""CPU-only, paired P0 simulation. Outputs live outside the source tree."""
import os, csv, time, argparse, json, hashlib, multiprocessing as mp
from pathlib import Path
import numpy as np
import c1signal as c1
from walker import Walker, Stage2, ActiveForceScale, KIT, mj, STATE, setup, actor, forward, capacity
from evaluate import digest
from p0r_auto import gate,root,get,sha
from p0r_conf import starts,version,configured

D=Path(os.environ['DELIVERY'])
RUN=Path(os.environ['RUN'])
HOST=os.environ['H']
cache={}
MODES=['bare','passive','nominal','context','dynamic']


def write(p,obj):
    tmp=p.with_suffix('.part')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,default=lambda a:a.item(),indent=2))
    tmp.replace(p)


class Bare(Walker):
    def __init__(self,w):
        m=self.m=mj.MjModel.from_xml_path(str(KIT/'smat_inputs/models/26muscle_3D/myoLeg26_BASELINE.xml'))
        setup(m)
        self.d=mj.MjData(m)
        self.h=Stage2().bind(m)
        assert m.nu==m.na==26 and m.neq==w.m.neq-2 and abs(m.body_mass.sum()-83.50026)<1e-5
        assert not any('hippo' in m.body(i).name.lower() for i in range(m.nbody))
        assert self.h.sensors==w.h.sensors and self.h.mg==float(m.body_mass.sum())*9.81
        for i in range(1,m.nbody):
            b=m.body(i); other=w.m.body(b.name)
            for key in ('mass','inertia','ipos'):
                np.testing.assert_allclose(getattr(b,key),getattr(other,key),atol=1e-7)
        self.mapj=[(m.joint(i),w.m.joint(m.joint(i).name)) for i in range(m.njnt)]
        self.x,self.y=[m.joint('pelvis_t'+s).qposadr[0] for s in 'xy']
        self.dx=m.joint('pelvis_tx').dofadr[0]
        self.ids=np.array([self.y,-1],np.int32)
        self.motors=np.array([],dtype=int)
        self.hist=np.empty(0)
        self.out=np.empty(11)
        self.call=(m._address,self.d._address,self.ids.ctypes.data,self.out.ctypes.data)
        self.nstate=mj.mj_stateSize(m,STATE)
        self.scale=ActiveForceScale(m)

    def transfer(self,w):
        d=self.d
        mj.mj_resetData(self.m,d)
        for j,b in self.mapj:
            d.joint(j.name).qpos[:]=w.d.joint(b.name).qpos
            d.joint(j.name).qvel[:]=w.d.joint(b.name).qvel
        for i in range(26):
            a=w.m.actuator(self.m.actuator(i).name).id
            d.act[self.m.actuator_actadr[i]]=w.d.act[w.m.actuator_actadr[a]]
            d.ctrl[i]=w.d.ctrl[a]
        self.k=0
        self.reset_count=1
        d.time=self.t0=w.t0
        self.x0=w.x0
        self.target=w.target
        mj.mj_forward(self.m,d)
        self.path_reset()
        np.testing.assert_array_equal(self.obs()[:60],w.obs()[:60])


def pose(w):
    p=w.d.body('pelvis')
    return np.array([*p.xpos,np.arctan2(p.xmat[3],p.xmat[0])])


def loads(w,check=False):
    """Cuff is body 1. The linear connect residual is p1-p2 in world axes."""
    m,d=w.m,w.d
    arr=[]
    for eq,side in zip(w.ids[1:3],'rl'):
        idx=np.flatnonzero((d.efc_type==int(mj.mjtConstraint.mjCNSTR_EQUALITY))&(d.efc_id==eq))
        if len(idx)!=3: raise ValueError('connect rows missing')
        b=m.eq_obj2id[eq]
        force=-d.efc_force[idx]
        pos=d.xpos[b]+d.xmat[b].reshape(3,3)@m.eq_data[eq,3:6]
        hip=m.joint('hip_flexion_'+side)
        axis=d.xaxis[hip.id]
        arm=pos-d.xanchor[hip.id]
        tau=np.dot(axis,np.cross(arm,force))
        if check:
            J=np.empty((3,m.nv))
            mj.mj_jac(m,d,J,None,pos,b)
            np.testing.assert_allclose(tau,(J.T@force)[hip.dofadr[0]],atol=1e-7)
            v=np.zeros(d.nefc); v[idx]=d.efc_force[idx]
            g=np.empty(m.nv); mj.mj_mulJacTVec(m,d,g,v)
            np.testing.assert_allclose(tau,g[hip.dofadr[0]],atol=1e-6)
        arr.extend([*force,tau,d.qfrc_constraint[hip.dofadr[0]]-tau,*arm])
    return arr


def init():
    global dressed,naked,cache
    dressed=Walker()
    naked=Bare(dressed)
    cache={}


def start(split,i,mode,speed,human,device):
    if split not in cache:
        path=starts(split)
        with np.load(path,allow_pickle=False) as z:
            cache[split]={k:z[k] for k in ['state','history','source','phase','tick','split','fraction']}
    z=cache[split]
    assert z['split'][i]==split
    w=dressed
    w.target=speed
    w.reset_count=0
    w.reset(state=z['state'][i],history=z['history'][i])
    assert not w.hist.any()
    if mode=='bare':
        naked.transfer(w)
        w=naked
    w.human=actor(human)
    w.path_width=w.human[0].shape[1]
    pi=actor(device) if device else None
    return w,pi,z


def costs(I,T,Dx):
    return dict(integral=I,per_s=I/T,per_m=I/Dx if Dx>0 else None,
                normalized=I/(26*Dx) if Dx>0 else None)


def compute(t,active,bare,reset_count):
    p=t['pose']
    n=len(p)-1
    dt=t['time'][-1]
    dx,dy=p[-1,:2]-p[0,:2]
    initial=p[0,3]
    rel=dy*np.cos(initial)-dx*np.sin(initial)
    o=t['interval']
    contacts=np.where(np.diff(t['feet'].astype(int),axis=0)>0)[1]
    alt=int(np.count_nonzero(np.diff(contacts)))
    fall=o[:,0].min()<.70
    full=(n==4500 and abs(dt-90)<1e-6 and not fall)
    speed=dx/dt
    I=t['a2'].sum()/1200
    np.testing.assert_allclose(I,(o[:,8]*t['steps']).sum()/1200,rtol=1e-10)
    ok=full and reset_count==1 and .81<=speed<=.99 and alt>=4
    hard=True
    gap=motor=slew=hinge=None
    if not bare:
        gap=o[:,1:3].max()
        motor=np.abs(o[:,3:5]).max()
        hinge=o[:,5].max()
        cmd=t['cmd']
        slew=np.abs(np.diff(cmd,axis=0,prepend=np.zeros((1,2)))).max()*50
        hard=bool(motor<=4.00001 and slew<=32.0001 and np.max(abs(cmd))<=4.00001 and
                  np.max(abs(cmd)-np.minimum(1,np.arange(n)/50)[:,None]*4)<=1e-5 and
                  np.max(abs(cmd-o[:,3:5]))<1e-6)
        ok=ok and hard and gap<=50 and hinge==0 and (motor>1e-5 if active else motor==0)
    return dict(seconds=dt,steps=int(t['steps'].sum()),completed=bool(full),fall=bool(fall),
        resets=reset_count,distance=dx,speed=speed,dy=dy,abs_dy=abs(dy),peak_dy=np.max(abs(p[:,1]-p[0,1])),
        yaw0_deg=np.degrees(initial),yaw_change_deg=np.degrees(np.unwrap(p[:,3])[-1]-initial),
        relative_dy=rel,min_height=o[:,0].min(),alt=alt,gap=gap,hinge=hinge,motor=motor,slew=slew,
        hard=hard,old=bool(ok),passed=bool(ok and abs(dy)<=1),pos_work=None if bare else o[:,9].sum(),
        neg_work=None if bare else o[:,10].sum(),first5=t['a2'][:6000].mean() if dt>=5-1e-7 else None,
        **costs(I,dt,dx))


def episode(args):
    gate()
    split,i,mode,out,human,dev,speed,save=args
    path=Path(out)/f'{mode}-{i:02d}'
    path.mkdir(parents=True,exist_ok=True)
    sig=dict(index=i,mode=mode,split=split,speed_input=speed,human=digest(human),
             policy=digest(dev) if dev else None,host=HOST)
    if os.environ.get('P0R_ACTIVE'):
        sig.update(bank=sha(starts(split)),code=version(),config=os.environ.get('P0R_EVAL_ID','diagnosis'))
    if split=='c1test':
        from c1test import authorize
        authorize(sig,path)
    if (path/'ok').is_file():
        r=json.loads((path/'metrics.json').read_text())
        assert all(r[k]==v for k,v in sig.items()) and (path/'ok').read_text()==digest(path/'metrics.json')
        return r
    if split=='blind':
        lock=get(root()/'blind.lock')
        assert lock and lock['bank']==sig['bank'] and lock['code']==version()
        assert lock['human']==sig['human'] and lock['policies'][mode]==sig['policy'] and lock['speed']==speed
        assert i in lock['split'][HOST] and Path(out).resolve()==(root()/'final').resolve()
    if split in ('blind','heldout','c1test'):
        with (path/'started').open('x') as f: f.write(json.dumps(sig))
    w,pi,z=start(split,i,mode,speed,human,dev)
    active=pi is not None
    bare=mode=='bare'
    t0=time.monotonic()
    b=np.zeros((24,68))
    hist=[]
    footids=[w.m.body('calcn_'+s).id for s in 'rl']
    phys=[]
    poses=[pose(w)]
    states=[w.save()]
    times=[0.]
    fatigue=mode=='dynamic' or mode in c1.FATIGUE
    for k in range(4500):
        rho=capacity(k/50,90) if fatigue else (1.,1.)
        if fatigue: w.scale.set(rho)
        actual=np.array(w.scale.ratios())[:,0]
        x=w.obs()
        if x[64]!=np.float32(speed): raise AssertionError('human feature mismatch')
        u=forward(w.human,x)
        if mode in c1.NEW:
            enc=c1.observe(w,mode,rho)
        else:
            enc=w.device(rho if mode in ('context','dynamic','oldctx') else ()) if active else np.empty(0)
        action=forward(pi,enc) if active else None
        if mode=='probe':
            # Constant amplitude phase-locked command inside the original Walker shield.
            phase=2*np.pi*(float(z['fraction'][i])+k/(50*float(os.environ['P0R_PERIOD'])))
            a=float(os.environ['P0R_SIGN'])*.125*np.sin(phase)
            action=np.array([a,-a])
        done=w.step(raw=u,exo=action,trace=b)
        times.append(w.elapsed)
        poses.append(pose(w))
        states.append(w.save())
        phys.append(b[:w.n].copy())
        hist.append((w.out.copy(),w.n,x,u,w.feet(),w.d.xpos[footids].copy(),w.hist.copy(),enc,
            action if active else np.empty(0),w.reason,actual,loads(w) if not bare else [],w.d.ctrl.copy()))
        if done: break
    mat=np.concatenate(phys)
    t=dict(zip('interval steps human_in human_out feet heels cmd exo_in raw shield capacity loads ctrl'.split(),map(np.asarray,zip(*hist))))
    t.update(pose=np.array(poses),state=np.array(states),time=np.array(times),a2=mat[:,14])
    for v in t.values(): assert np.isfinite(v).all()
    if mode in ('context','dynamic'):
        np.testing.assert_allclose(1+.3*t['exo_in'][:,4:],t['capacity'],atol=1.e-6)
    if not fatigue: assert np.all(t['capacity']==1.)
    if mode in c1.ALL:c1.check(mode,t)
    np.testing.assert_allclose(mat[:,0]-w.t0,np.arange(len(mat))/1200,atol=1e-7,rtol=0)
    np.testing.assert_allclose(t['a2'],(mat[:,42:]**2).sum(1),atol=1e-10)
    r=compute(t,active,bare,w.reset_count)
    if os.environ.get('H1_ACTIVE'):
        assert split in ('dev','wide') and mode=='passive' and speed==1.25
        assert t['human_out'].shape==(len(hist),26) and np.isfinite(mat).all()
        assert (mat[:,4:6]==0).all() and not t['cmd'].any() and not t['ctrl'][:,w.motors].any()
        assert (t['capacity']==1).all() and w.reset_count==1
        assert abs(r['seconds']-r['steps']/1200)<1.e-6
        if r['completed']:assert r['steps']==108000 and len(hist)==4500
        r.update(checked_torque_substeps=len(mat),peak_actual_torque=0.,finite=True)
    r.update(sig,source=int(z['source'][i]),tick=int(z['tick'][i]),phase=float(z['phase'][i]),
             stride_fraction=float(z['fraction'][i]),weight_N=w.h.mg,wall=time.monotonic()-t0,
             start_sha=hashlib.sha256(z['state'][i].tobytes()).hexdigest())
    if mode in c1.ALL:
        r.update(capacity_sha=hashlib.sha256(t['capacity'].tobytes()).hexdigest(),
                 after20=max(0.,r['seconds']-20.))
        if r['completed']:
            post=t['a2'][24000:].sum()/1200
            travel=t['pose'][-1,0]-t['pose'][1000,0]
            r['post_per_m']=float(post/travel) if travel>0 else None
        if mode=='revised':
            inp=t['exo_in'].copy()
            active_rows=np.any(inp[:,4:]!=0,axis=1)
            if active_rows.any():
                inp=inp[active_rows];ctrl=inp.copy();ctrl[:,4:]=0
                def amp(v):return float(np.mean(np.square(v,dtype=np.float64))**.5)
                u=4*forward(pi,inp)
                np.testing.assert_allclose(u,t['raw'][active_rows]*4,rtol=0,atol=2e-6)
                r.update(delta_rms=amp(u-4*forward(pi,ctrl)),motor_rms=amp(t['cmd'][active_rows]),
                         changed_n=int(active_rows.sum()))
    if save=='h1':
        trace=path/'trace.npz'
        arrays={k:t[k] for k in ('time','pose','feet','state','human_in','human_out','steps','cmd','interval','ctrl','loads')}
        arrays.update(act=mat[np.cumsum(t['steps'])-1,42:].astype('f4'),
                      force=mat[np.cumsum(t['steps'])-1,16:42].astype('f4'))
        np.savez_compressed(trace,**arrays)
        r.update(trace_sha=digest(trace),sample_hz=50)
    elif save=='screen':
        # A full time series at every control interval. Substep aggregates retain the P0 cost.
        trace=path/'control.npz'
        kw={k:t[k] for k in ('pose','time','feet','steps','cmd','human_out','raw')}
        kw['safety']=t['interval'][:,[0,1,2,5,8]].astype('f4')
        np.savez_compressed(trace,**kw)
        r['control_sha']=sha(trace)
        save=False
    if save!='h1' and (save or r['fall']):
        tail=0 if save else max(0,len(hist)-101)
        at=int(t['steps'][:tail].sum())
        arrays={k:v[tail:] for k,v in t.items() if k!='a2'}
        arrays.update(a2=t['a2'][at:],act=mat[at:,42:].astype('f4'),force=mat[at:,16:42].astype('f4'),
                      height=mat[at:,1].astype('f4'))
        if not bare: arrays['mechanics']=mat[at:,2:14].astype('f4')
        trace=path/('trace.npz' if save else 'last2.npz')
        np.savez_compressed(trace,**arrays)
        r['trace_sha']=digest(trace)
    write(path/'metrics.json',r)
    (path/'ok').write_text(digest(path/'metrics.json'))
    return r


def batch(split,indices,modes,out,human,devices,speed=1.25,workers=8,save=True):
    jobs=[(split,i,m,out,human,devices.get(m),speed,save) for i in indices for m in modes]
    begin=time.monotonic()
    init()
    with mp.get_context('fork').Pool(min(len(jobs),workers)) as pool:
        rows=pool.map(episode,jobs,chunksize=1)
    write(Path(out)/'summary.json',rows)
    print(Path(out).name,len(rows),sum(r['passed'] for r in rows),round(time.monotonic()-begin,1),'seconds',flush=True)
    return rows


def devices(folder):
    return dict(nominal=folder/'nominal.npz',context=folder/'context.npz',dynamic=folder/'context.npz')


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('job',choices=['baseline','active','final'])
    a.add_argument('--models',type=Path,default=D/'models')
    opt=a.parse_args()
    human=opt.models/'human.npz'
    pi=devices(opt.models)
    if opt.job=='baseline':
        batch('dev',range(6),MODES[:2] if HOST=='A' else MODES[2:4],RUN/'baseline',human,pi)
        if HOST=='A': batch('dev',range(6),['passive'],RUN/'feature090',human,pi,.9)
    elif opt.job=='active':
        batch('dev',range(6),MODES[:3] if HOST=='A' else ['context'],RUN/'active',human,pi)
    else:
        lock=json.loads((opt.models/'lock.json').read_text())
        for name,sha in lock['files'].items(): assert digest(opt.models/name)==sha
        assert digest(D/'starts/heldout.npz')==lock['heldout']
        batch('heldout',range(15) if HOST=='A' else range(15,30),MODES,RUN/'final',human,pi,lock['input_speed'])

