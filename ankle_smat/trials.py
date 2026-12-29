"""Frozen H1 diagnostics. Physics arrays are left-end loads and right-end states."""
from common import *
import mujoco as mj
from concurrent.futures import ProcessPoolExecutor, as_completed

S=P['gates']['strict']
C=P['A0']
COLS='q0_rad q1_rad muscle_Nm tau_Nm independent_Nm pair2_N2 alignment_N force_N passive_N span_mm stroke_mm rate_mm_s clipped rate_limited slack_mm excess_mm'.split()

def field():
    _,an=host()
    orig=an.XML.parent.parent
    new=A0/'configs/field'
    p=orig/'terrain_config.xml'
    code=p.read_text().replace('size="50 10 1 30" nrow="100" ncol="500"','size="100 30 1 30" nrow="298" ncol="999"').replace('pos="40 0 -0.005"','pos="90 0 -0.005"')
    if 'ncol="999"' not in code or 'pos="90 0' not in code:raise ValueError('terrain version')
    if not (new/'terrain_config.xml').exists():
        shutil.copytree(orig,new,dirs_exist_ok=True)
        put(new/p.name,code)
    if (new/p.name).read_text()!=code:raise ValueError('field drift')
    for f in orig.rglob('*'):
        if f.is_file() and f!=p:assert sha(new/f.relative_to(orig))==sha(f)
    return new/an.XML.relative_to(orig)

def environment(mode,b):
    h,an=host()
    orig=an.XML
    try:
        an.XML=A0/'configs/field'/orig.parent.name/orig.name
        e=h.Trial(mode if mode in h.MODES else 'active',b)
    finally:an.XML=orig
    assert tuple(e.m.hfield_size[0])==(100,30,1,30) and e.m.geom('terrain').pos[0]==90
    return e

def debounce(raw):
    n=round(HZ*S['debounce_s'])
    state=raw[0].copy()
    count=np.zeros(2,int)
    out=[state.copy()]
    for x in raw[1:]:
        count=np.where(x!=state,count+1,0)
        mask=count>=n
        state[mask]=x[mask]
        count[mask]=0
        out.append(state.copy())
    return np.array(out)

def events(grf):
    on=debounce(grf>=S['contact_N'])
    return on,np.diff(on.astype(int),axis=0,prepend=on[:1].astype(int))==1

def rolling(hits,n):
    start=S['steady_from_s']*HZ
    win=S['window_s']*HZ
    if n<start+win:return False,False
    event=np.argwhere(hits[start+1:n+1])
    rolling_ok=all(np.max(np.diff(np.r_[0,np.flatnonzero(hits[start+1:n+1,j])+1,n-start+1]))<=win for j in range(2))
    alternate=len(event)>1 and np.all(np.diff(event[:,1])!=0) and np.all(np.diff(event[:,0])>0)
    return bool(rolling_ok),bool(alternate)

class Phase:
    """Causal onset estimator. No phase from the archive is passed to the controller."""
    def __init__(self):
        self.last=np.full(2,-10000)
        self.period=np.full(2,C['cycle_s']*HZ)
        self.n=np.zeros(2,int)
    def at(self,t,grf):
        current=grf>=S['contact_N']
        if not t:self.on=current.copy()
        self.n=np.where(current!=self.on,self.n+1,0)
        switch=self.n>=round(HZ*S['debounce_s'])
        self.on[switch]=current[switch]
        self.n[switch]=0
        for j in np.flatnonzero(switch&current):
            span=t-self.last[j]
            if HZ*.55<=span<=HZ*1.8:self.period[j]=span
            self.last[j]=t
        return (t-self.last)/self.period

def foot_ids(m):
    return {i:j for i in range(m.ngeom) for j,s in enumerate('rl')
            if m.body(m.geom_bodyid[i]).name in [b+'_'+s for b in ('calcn','toes','talus')]}

def vertical(m,d,feet):
    # The fixed plane lives on a welded child of world. Count it and the heightfield.
    total=np.zeros(2); wrench=np.empty(6)
    for i,c in enumerate(d.contact):
        a,b=c.geom
        if a in feet and m.body_weldid[m.geom_bodyid[b]]==0:side,sgn=feet[a],-1.
        elif b in feet and m.body_weldid[m.geom_bodyid[a]]==0:side,sgn=feet[b],1.
        else:continue
        mj.mj_contactForce(m,d,i,wrench)
        total[side]+=sgn*(c.frame[2::3]@wrench[:3])
    return total

def gate(r):
    errors=[]
    if r['fall']:errors.append('fall')
    if abs(r['elapsed_s']-90)>1e-6 or r['nsub']!=108000:errors.append('incomplete')
    if not S['speed_m_s'][0]<=r['speed_m_s']<=S['speed_m_s'][1]:errors.append('speed')
    if abs(r['lateral_m'])>S['abs_end_lateral_m']:errors.append('drift')
    for k in ('both_5s','alternating','finite','in_bounds','single_reset'):
        if not r[k]:errors.append(k)
    if r['hard']:errors.append('hard')
    return errors

def summarize(e,v,z,n,k,mode,idx,b):
    m=e.m
    T=v['time']
    h=e.summary()
    ankle=h.pop('ankle')
    for key,val in v.items():
        if not np.isfinite(val).all():raise ArithmeticError(key)
    if not np.isfinite(z).all():raise ArithmeticError('device')
    pos=v['points']; path=pos[:,0,:2]-pos[0,0,:2]
    x,y=path.T
    on,hits=events(v['vgrf_N'])
    both,alt=rolling(hits,n)
    v['on']=on;v['hit']=hits
    # Foot sliding indicator: minimum planar speed among heel/toe while loaded.
    ft=pos[:,[4,5,9,10],:2].reshape(n+1,2,2,2)
    slip=np.linalg.norm(np.diff(ft,axis=0),axis=-1).min(axis=2)/np.diff(T)[:,None]
    slip_mask=on[:-1]&on[1:]
    travel=np.linalg.norm(np.diff(path,axis=0),axis=1).sum()
    q0,q1,th,tau,ind,pair2,align,F,pas,span,st,rate,sat,rl,slack,excess=z.transpose(2,0,1)
    ai=[m.joint('ankle_angle_'+s).id for s in 'rl']
    lo,hi=m.jnt_range[ai].T
    rom=np.maximum(lo-np.minimum(q0,q1),np.maximum(q0,q1)-hi)
    tau_err=np.abs(tau-ind)
    pair=pair2**.5
    limits=np.array([t.rest_mm*.30 for t in e.suit.mounts]) if e.suit else np.zeros(2)
    tol=S['overlimit_tol']
    cmd=v['command_N']
    hard_rom=rom>S['ankle_numerical_tolerance_rad']
    illegal=(F< -tol)|(F>100+tol)|(st< -tol)|(st>limits+tol)|(rate< -500-tol)|(rate>300+tol)
    fail_torque=tau_err>np.maximum(C['moment_abs_Nm'],C['moment_relative']*np.abs(ind))
    direction=(align < -tol) | ((F>tol)&(ind>=0)) | (np.abs(align-F)>tol)
    hard_force=bool(np.any(illegal|fail_torque|direction|(pair>C['pair_error_N'])) or (cmd<0).any() or (cmd>100).any())
    hw=(q1-q0)*th; ex=(q1-q0)*tau; axis=rate*.001*F*DT
    p=v['act2_integral'].sum()
    assert abs(p-e.integral)<1e-8
    h.update(mode=mode,index=idx,source=int(b['source'][idx]),phase_bin=int(b['fraction'][idx]*6),
        nsub=k,ticks=n,both_5s=both,alternating=alt,finite=True,
        in_bounds=bool((pos[:,:,0]>=-10).all() and (pos[:,:,0]<=190).all() and (abs(pos[:,:,1])<=30).all()),
        single_reset=True,hard=bool(hard_rom.any() or hard_force),hard_force=hard_force,
        ankle_over_count=int(hard_rom.sum()),ankle_over_deg=float(np.degrees(max(0.,rom.max()))),
        tau_error_Nm=tau_err.max(),pair_error_N=pair.max(),wrong_direction=int(direction.sum()),
        initial_heading_deg=v['heading_deg'][0],max_heading_deg=np.abs(v['heading_deg']).max(),
        rms_heading_deg=np.sqrt(np.mean(v['heading_deg']**2)),max_lateral_m=np.abs(y).max(),
        rms_lateral_m=np.sqrt(np.mean(y*y)),path_m=travel,min_x_m=pos[:,:,0].min(),max_x_m=pos[:,:,0].max(),
        backtrack_1s_m=max(0.,-np.min(x[HZ:]-x[:-HZ])) if n>=HZ else None,
        slip_mean_m_s=float(np.mean(slip[slip_mask])) if slip_mask.any() else None,
        activation_per_s=p/T[-1],init_hash=arr(np.r_[v['qpos'][0],v['qvel'][0],v['act'][0]]),
        init_obs60_max_abs=np.abs(v['obs'][0,:60]-b['obs'][idx,:60]).max(),
        init_sensor_delta_BW=np.abs(v['obs'][0,60:64]-b['obs'][idx,60:64]).max(),
        init_stroke_mm=[0,0],reset_residual=np.max(np.abs(v['act'][0]-b['state'][idx,129:155])))
    for j,s in enumerate(SIDES):
        for key,value in dict(hits=hits[:,j].sum(),min_N=F[:,j].min(),max_N=F[:,j].max(),
             at_cap=(F[:,j]>=100-tol).mean(),rate_limit=rl[:,j].mean(),max_stroke_mm=st[:,j].max(),
             max_passive_N=pas[:,j].max(),min_arm_torque=ind[:,j].min()).items():h[s+'_'+key]=value
        for kind,w in [('human',hw),('exo_ankle',ex),('line',axis)]:
            h[s+'_'+kind+'_pos_J']=w[:,j].clip(min=0).sum()
            h[s+'_'+kind+'_neg_J']=w[:,j].clip(max=0).sum()
    h['errors']=gate(h);h['strict']=not h['errors']
    return h,ankle

def simulate(mode,idx,split='wide',seconds=90,*,starts=None,policy=None,speed_input=None):
    h,an=host()
    _,weights=h.inputs()
    b=bank(split) if starts is None else starts
    if policy is not None:weights=policy
    e=environment(mode,b); e.reset(idx)
    m,d=e.m,e.d
    feet=foot_ids(m)
    ankle=[m.joint('ankle_angle_'+s).id for s in 'rl']
    take=[m.jnt_qposadr[i] for i in ankle]; dof=[m.jnt_dofadr[i] for i in ankle]
    assert (d.qpos[take]==d.qpos[ankle]).all()
    ids=[[m.joint(n+'_'+s).id for n in ('hip_flexion','knee_angle','ankle_angle')] for s in 'rl']
    sites=[[m.site(s+'_'+n+'_btm').id for n in ('heel','toe')] for s in 'rl']
    N=seconds*HZ
    v={name:np.zeros((N+1,*shape)) for name,shape in dict(time=(),qpos=(60,),qvel=(60,),act=(26,),
        action=(26,),obs=(67,),vgrf_N=(2,),command_N=(2,),heading_deg=(),points=(11,3),phase=(2,),
        act2_integral=(26,),muscle_force_N=(26,),ankle_state=(12,),coeff_LR=(2,),phys_index=()).items()}
    z=np.zeros((N*24,2,len(COLS)))
    phase=Phase()
    def snapshot(t):
        v['time'][t]=d.time;v['qpos'][t]=d.qpos;v['qvel'][t]=d.qvel;v['act'][t]=d.act
        v['obs'][t]=e.observe()
        if speed_input is not None:v['obs'][t,64]=speed_input
        v['vgrf_N'][t]=vertical(m,d,feet)
        v['muscle_force_N'][t]=d.actuator_force
        pel=d.body('pelvis')
        v['points'][t,0]=pel.xpos
        v['heading_deg'][t]=np.degrees(np.arctan2(pel.xmat[3],pel.xmat[0]))
        for j in range(2):
            v['points'][t,1+j*5:4+j*5]=d.xanchor[ids[j]]
            v['points'][t,4+j*5:6+j*5]=d.site_xpos[sites[j]]
        v['coeff_LR'][t]=1
        v['phys_index'][t]=k
        if e.suit:v['ankle_state'][t]=e.exo_observation()
        v['phase'][t]=phase.at(t,v['vgrf_N'][t])
    k=0;snapshot(0)
    for i in range(N):
        if i%100==0 and (ROOT/'STOP').exists():raise InterruptedError('STOP')
        act=h.actor(weights,v['obs'][i])
        ph=v['phase'][i]
        a,bound=C['phase_fraction']
        cmd={'pulse':h.pulse(i),'constant':np.full(2,40.),'phase':40.*((ph>=a)&(ph<bound))}.get(mode,np.zeros(2))
        v['command_N'][i]=cmd;v['action'][i]=act
        d.ctrl[:]=.5+.5*np.clip(act,-1.,1.)
        for _ in range(e.nsub):
            before=d.qpos[take]
            if e.suit:rows=e.suit.substep(d,cmd,e.other_forces)
            else:
                d.qfrc_applied[:]=e.other_forces
                mj.mj_step(m,d)
            for j,s in enumerate(SIDES):
                pos=take[j];vel=dof[j];joint=ankle[j]
                u=z[k,j]
                u[0]=before[j];u[1]=d.qpos[pos];u[2]=d.qfrc_actuator[vel]
                if not e.suit:continue
                r=rows[s];f=r['foot_force_N'];p=r['shank_force_N']+f
                # Euler step2 leaves xanchor and xaxis at step1; qpos is already advanced.
                x,y,w=r['B_m']-d.xanchor[joint]
                l,q,g=d.xaxis[joint]
                ind=l*(y*f[2]-w*f[1])+q*(w*f[0]-x*f[2])+g*(x*f[1]-y*f[0])
                u[3:]=(d.qfrc_applied[vel],ind,p@p,f@r['direction'],r['total_N'],r['passive_N'],
                     r['span_mm'],r['stroke_mm'],r['stroke_rate_mm_s'],r['range_limited'],r['rate_limited'],r['slack_mm'],r['excess_mm'])
            k+=1
            e.integral+=float(d.act@d.act)*DT
            v['act2_integral'][i+1]+=d.act*d.act*DT
            e.fell=bool(d.qpos[e.height]<S['pelvis_min_m'])
            if e.fell:break
        if e.suit:
            e.previous_request[:]=cmd;e.previous_force[:]=z[k-1,:,7]
        mj.mj_forward(m,d)
        e.tick+=1
        y=d.body('pelvis').xpos[1];e.vy=.96*e.vy+.04*(y-e.prev_y)*HZ;e.prev_y=y
        if not np.isfinite(d.qvel).all() or np.any(d.warning.number) or abs(d.time-k*DT)>1e-7:raise ArithmeticError((mode,idx,k))
        snapshot(i+1)
        if e.fell:break
    n=e.tick
    v={key:x[:n+1] for key,x in v.items()};z=z[:k]
    r,extra=summarize(e,v,z,n,k,mode,idx,b)
    return r,extra,v,z

def paths(mode,idx):
    name=f'{mode}-{idx:02d}'
    return A0/'evaluation/closed'/f'{name}.json', A0/'trajectories'/f'{name}.npz'

def job(mode,idx):
    p,zp=paths(mode,idx)
    with lock(ROOT/'ops/locks'/p.stem):
        if p.exists():
            rec=read(p)
            if not zp.exists() or rec['sha256']!=sha(zp):raise ValueError('invalid archive')
            if rec['code']!=sha(__file__) or rec['protocol']!=sha(HERE/'protocol.yaml'):raise ValueError('version changed')
            return rec['summary']
        t=time.monotonic()
        r,extra,v,z=simulate(mode,idx)
        compressed(zp,**v,physics=z,col=np.array(COLS))
        put(p,dict(summary=r,metrics=extra,seconds=time.monotonic()-t,sha256=sha(zp),code=sha(__file__),
                   protocol=sha(HERE/'protocol.yaml'),human=sha(SEED/'h1_selected.npz'),bank=sha(SEED/'wide.npz')))
        return r

def main(workers=4):
    preflight();field()
    short=read(A0/'configs/splits.json')['wide']['short']
    tasks=[(m,i) for i in short for m in C['closed_loop']]
    with ProcessPoolExecutor(workers) as pool:
        jobs=[pool.submit(job,*task) for task in tasks]
        for f in as_completed(jobs):
            r=f.result()
            print(r['mode'],r['index'],round(r['elapsed_s'],3),round(r['speed_m_s'],3),round(r['lateral_m'],3),r['errors'],flush=True)
        records=[f.result() for f in jobs]
    assert all(len({r['init_hash'] for r in records if r['index']==i})==1 for i in short)
    table(A0/'evaluation/closed.csv',records)

if __name__=='__main__':
    with lock(ROOT/'ops/locks/closed'):
        main(int(sys.argv[1]) if len(sys.argv)>1 else 4)
