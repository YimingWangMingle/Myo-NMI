"""Deterministic v1.4 only, from the audited A0-R rollout."""
from basis import *
def advance(e):
    mj.mj_forward(e.m,e.d);e.tick+=1
    y=e.d.body('pelvis').xpos[1]
    e.vy=.96*e.vy+.04*(y-e.prev_y)*HZ;e.prev_y=y
def work(x):
    return [float(x.clip(min=0).sum()),float(x.clip(max=0).sum())]
PHYS='q0_rad q1_rad human_Nm device_Nm total_N passive_N active_N stroke_mm rate_mm_s span_mm cuff_mm reference_N actuator_J bone_J delta_U_J loss_J rate_limit range_limit force_limit overload_N pair_N tau_err_Nm align_error_N slack_mm'.split()
def simulate(cid,idx,out=None,seconds=90,heartbeat=None,policy=T/"latest.npz",split="dev"):
    v,mode='14',C[cid];an,demo,ex=load(v);B=bank(split);W=weights(policy);wh=sha(policy)
    e=make(mode,split);e.reset(idx);m,d=e.m,e.d;feet=foot_ids(m)
    assert e.nsub==24 and e.tick==0
    ank=[m.joint('ankle_angle_'+s).id for s in 'rl'];take=list(m.jnt_qposadr[ank]);dof=list(m.jnt_dofadr[ank])
    joint=[[m.joint(n+'_'+s).id for n in ('hip_flexion','knee_angle','ankle_angle')] for s in 'rl']
    sites=[[m.site(s+'_'+n+'_btm').id for n in ('heel','toe')] for s in 'rl']
    N=round(seconds*HZ)
    a={x:np.zeros((N+1,*shape)) for x,shape in dict(time=(),qpos=(60,),qvel=(60,),act=(26,),action=(26,),obs=(67,),
          vgrf_N=(2,),command_N=(2,),points=(11,3),phase=(2,),act2_integral=(26,),phys_index=(),heading_deg=()).items()}
    # True 30 Hz rendering samples aligned to the physical ticks.
    frames=np.empty((N*24//40+1,60+60+26))
    z=np.zeros((N*24,2,len(PHYS))) if e.suit else np.zeros((N*24,2,3))
    t=Phase();k=0;bounds=True;ground={name:0 for name in ('ground-plane','terrain')}
    def snapshot(i):
        a['time'][i]=d.time;a['qpos'][i]=d.qpos;a['qvel'][i]=d.qvel;a['act'][i]=d.act
        a['obs'][i]=obs(e);a['vgrf_N'][i]=vertical(m,d,feet)
        if i<120:
            for contact in d.contact:
                p,q=contact.geom
                g=q if p in feet else p if q in feet else -1
                if g>=0 and m.geom(g).name in ground:ground[m.geom(g).name]+=1
        pel=d.body('pelvis');a['points'][i,0]=pel.xpos
        a['heading_deg'][i]=np.degrees(np.arctan2(pel.xmat[3],pel.xmat[0]))
        for j in range(2):
            a['points'][i,1+j*5:4+j*5]=d.xanchor[joint[j]]
            a['points'][i,4+j*5:6+j*5]=d.site_xpos[sites[j]]
        a['phys_index'][i]=k;a['phase'][i]=t.at(i,a['vgrf_N'][i])
    snapshot(0)
    for i in range(N):
        act=demo.actor(W,a['obs'][i])
        cmd=np.zeros(2)
        a['command_N'][i]=cmd;a['action'][i]=act
        d.ctrl[:]=.5+.5*np.clip(act,-1.,1.)
        for _ in range(24):
            if k%40==0:
                f=frames[k//40];f[:60]=d.qpos;f[60:120]=d.qvel;f[120:]=d.act
            before=d.qpos[take]
            rows=force_step(e,v,cmd)
            if not (-10<=d.qpos[e.x]<=190 and abs(d.body('pelvis').xpos[1])<=30):bounds=False
            if d.warning.number.any():raise ArithmeticError(('solver warning',k))
            for j,s in enumerate(SIDE):
                u=z[k,j];u[0]=before[j];u[1]=d.qpos[take[j]];u[2]=d.qfrc_actuator[dof[j]]
                if rows is None:continue
                r=rows[s];force=r['foot_force_N'];pair=force+r['shank_force_N']
                x,y,w=r['B_m']-r['hinge'];l,q,g=r['axis']
                cross=l*(y*force[2]-w*force[1])+q*(w*force[0]-x*force[2])+g*(x*force[1]-y*force[0])
                tau=d.qfrc_applied[dof[j]]-e.other_forces[dof[j]]
                u[3:]=tau,r['total_N'],r['passive_N'],r['active_N'],r['stroke_mm'],r['stroke_rate_mm_s'],r['span_mm'],r['cuff_mm'],r.get('reference_N',r['passive_N']),r.get('actuator_J',r['total_N']*DT*r['stroke_rate_mm_s']*.001),r.get('bone_J',tau*(u[1]-u[0])),r.get('storage_change_J',0.),r.get('loss_J',0.),r['rate_limited'],r['range_limited'],r.get('force_limited',False),r.get('overload_N',0.),(pair@pair)**.5,abs(cross-tau),abs(force@r['direction']-r['total_N']),r['slack_mm']
            k+=1
            e.integral+=float(d.act@d.act)*DT
            a['act2_integral'][i+1]+=d.act*d.act*DT
            e.fell=bool(d.qpos[e.height]<.7)
            if e.fell:break
        if e.suit:e.previous_request[:]=cmd;e.previous_force[:]=z[k-1,:,4]
        advance(e)
        if not np.isfinite(d.qvel).all() or np.any(d.warning.number) or abs(d.time-k*DT)>1e-7:raise ArithmeticError((cid,idx,k))
        snapshot(i+1)
        if heartbeat and i%100==0:heartbeat(k*DT)
        if e.fell:break
    n=e.tick;a={x:y[:n+1] for x,y in a.items()};z=z[:k]
    frames=frames[:(k+39)//40]
    assert np.isfinite(z).all() and all(np.isfinite(x).all() for x in a.values())
    on,hit=events(a['vgrf_N']);both,alt=rolling(hit,n);a.update(on=on,hit=hit)
    pos=a['points'];dy=pos[:,0,1]-pos[0,0,1]
    lo,hi=m.jnt_range[ank].T;rom=np.maximum(lo-z[:,:,:2].min(axis=2),z[:,:,:2].max(axis=2)-hi)
    err=rom>LOCKED['gates']['strict']['ankle_numerical_tolerance_rad']
    x=float(d.qpos[e.x]-e.x0);p=a['act2_integral'].sum()
    assert abs(p-e.integral)<1e-8
    r=dict(cid=cid,version=v,mode=mode,index=idx,host=H,source=int(B['source'][idx]),mass_kg=m.body_mass.sum(),ticks=n,nsub=k,
       fall=e.fell,elapsed_s=d.time,forward_m=x,speed_m_s=x/d.time,lateral_m=float(e.prev_y-e.y0),max_lateral_m=np.abs(dy).max(),
       both_5s=both,alternating=alt,finite=True,in_bounds=bool(bounds and (pos[:,:,0]>=-10).all() and (pos[:,:,0]<=190).all() and (abs(pos[:,:,1])<=30).all()),
       single_reset=True,hard_human=bool(err.any()),ankle_peak_deg=float(np.degrees(max(0.,rom.max()))),hard_force=False,
       complete=bool(k==108000 and not e.fell),reason='fall' if e.fell else 'horizon' if k==108000 else 'short-test',
       first5=bool(e.fell and d.time<=5+1e-9),activation_integral=p,J_s_per_m=p/x if x>0 else None,
       init_hash=arr(np.r_[a['qpos'][0],a['qvel'][0],a['act'][0]]),action_hash=arr(a['action']),q_hash=arr(a['qpos']),v_hash=arr(a['qvel']),contacts=ground,
       fixed=arr(W[0]),model=timing_model(e),fields={name:arr(y) for name,y in a.items()},policy=wh,split=split,lock=sha("inputs.lock.json"),eval_steps=0)
    r['side']={}
    for j,s in enumerate(SIDE):
        zz=z[:,j];dq=zz[:,1]-zz[:,0];muscle=zz[:,2];outcome=dict(human_work=work(muscle*dq),human_mean_Nm=muscle.mean(),human_peak_Nm=abs(muscle).max(),
                rom_steps=err[:,j].sum(),hits=hit[:,j].sum())
        if e.suit:
            u=a['command_N'][:-1,j].repeat(24)[:k]
            tau,F,pas,act,st,rate,span,cuff,ref,drive,bone,du,loss,rl,rg,fl,over,pair,terr,align,slack=zz[:,3:].T
            cap=e.suit.mounts[j].rest_mm*.30;eps=1e-8;limited=act
            bad=(F< -eps)|(act< -eps)|(pas< -eps)|(limited>100+0.01)|(st< -eps)|(st>cap+eps)|(rate< -500-eps)|(rate>300+eps)|(u<0)|(u>100)|(cuff< -eps)|(cuff>=span)|(slack< -eps)|(pair>.01)|(terr>np.maximum(.05,.02*np.abs(tau)))|(align>eps)|((tau>=0)&(F>eps))|(abs(pas+act-F)>1e-7)
            r['hard_force']|=bool(bad.any())
            zero=u==0
            outcome.update(violations=bad.sum(),mean_N=F.mean(),peak_N=F.max(),active_min=act.min(),active_peak=act.max(),active_mean=act.mean(),passive_mean=pas.mean(),passive_peak=pas.max(),
                peak_stroke=st.max(),cap_fraction=np.mean(limited>=100-eps),rate_fraction=rl.mean(),range_fraction=rg.mean(),force_limit_fraction=fl.mean(),
                device_work=work(tau*dq),drive_work=work(drive),bone_work=work(bone),device_mean_Nm=tau.mean(),device_peak_Nm=abs(tau).max(),
                zero_s=zero.sum()*DT,zero_avg=F[zero].mean() if zero.any() else None,zero_peak=F[zero].max() if zero.any() else None,residual_active_Ns=act[zero].sum()*DT,
                overload_peak=over.max(),reference_N=ref.mean(),pair_N=pair.max(),alignment_N=align.max(),tau_err_Nm=terr.max(),loss_J=loss.sum() if v=='14' else None,
                balance_J=(drive-bone-du-loss).sum() if v=='14' else None,storage_change_J=du.sum() if v=='14' else None)
        r['side'][s]=outcome
    r['hard']=r['hard_human'] or r['hard_force']
    r['errors']=gate(r);r['strict']=not r['errors']
    r['gait']=compare(a,r['mass_kg']) if r['strict'] else None
    if r['gait'] is not None:r['gait']={k:r['gait'][k] for k in ('worst','per_side','strides','scalars')}
    if out is not None:
        # Control states and failures lossless. Force series 1200 Hz, full precision gate evaluation before storage.
        compressed(out,**a,render=frames,physics=z if e.fell else z.astype('f4'),columns=np.array(PHYS[:z.shape[2]]))
    assert sha(policy)==wh and not a['command_N'].any()
    if out is not None:r['archive']=sha(out)
    return r
