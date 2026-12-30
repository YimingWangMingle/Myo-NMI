"""R3/R4: prescribed shank-relative ankle motion, real MuJoCo generalized forces.
The oracle integrates the unilateral contact analytically, separately from vendor code.
"""
from base import *
import math
from math import sin,cos,exp,hypot
MC=('q_rad command_N total_N active_N passive_N reference_N torque_Nm '
    'cuff_mm stroke_mm slack_mm rate_mm_s overload_N rate_limit range_limit force_limit '
    'span_mm arm_m delta_storage_J loss_J motor_J bone_J boundary_J spring_return_J '
    'force_err_N torque_err_Nm pair_N geometry_err_mm state_err_mm energy_err_J '
    'excess_mm upper_work_J heel_work_J initial_U_J cap_extra_J line_mean_N '
    'drive_err_J align_err_N ref_err_N target_mm').split()
N={name:i for i,name in enumerate(MC)}
def _authorized_mount():
    config=read('runtime/14/kit/exosuit.json')
    legacy=read('runtime/11/kit/exosuit.json')
    values=config['installation_reference']['anchors_mm']
    assert values==legacy['installation_reference']['anchors_mm']
    assert config['tunable']['heel_offset_mm']==legacy['tunable']['heel_offset_mm']
    ax,ay,az=values['A'];hx,hy,hz=values['H']['R']
    assert values['H']['R']==values['H']['L'] and hz==az==0
    offsets=config['tunable']['heel_offset_mm']['value']
    assert offsets['R']==offsets['L']
    return ax,ay,hx-offsets['R'],hy
_AX,_AY,_BX,_BY=_authorized_mount()
def geometry(q):
    # The reference receives authorized coordinates separately from the simulator.
    x=_BX*cos(q)-_BY*sin(q);y=_BX*sin(q)+_BY*cos(q)
    u=_AX-x;w=_AY-y
    L=hypot(u,w);a=(x*w-y*u)/L*.001
    return L,a
def unilateral(start,stop,stored,h):
    """Contact occurs where a ramp reaches free relaxation and the traction remains positive.
    Return mean, terminal deflection and dissipation in SI work units. Default k=2, c=.02.
    """
    k=2.;tau=.01;d0=max(stored,start,0.);slope=(stop-start)/h
    t1=h
    if slope<0:t1=max(0.,min(h,start/(-slope)-tau))
    def gap(t):return start+t*slope-d0*exp(-t/tau)
    if t1==0. or gap(t1)<=0.:
        end=d0*exp(-h/tau)
        return 0.,end,.001*(d0*d0-end*end)
    t0=0.
    if gap(0.)<0.:
        left,right=0.,t1
        for _ in range(48):
            mid=(left+right)*.5
            if gap(mid)>0:right=mid
            else:left=mid
        t0=(left+right)*.5
    x0=max(0.,start+slope*t0);x1=max(0.,start+slope*t1)
    f0=k*x0+.02*slope;f1=k*x1+.02*slope
    avg=max(0.,.5*(f0+f1)*(t1-t0)/h)
    end=x1*exp((t1-h)/tau)
    dissipated=.001*(d0*d0-x0*x0+x1*x1-end*end+.02*slope**2*(t1-t0))
    return avg,end,max(0.,dissipated)
def legacy_U(x):
    return .002*min(25.,max(0.,x))**2+.1*max(0.,x-25.)
def measure(v,m,d,mounts,state,q,q1,cmd,h,fixed=False):
    """Clamp the joint trajectory; evaluate both applied and committed loads, no artificial forces in R5."""
    ex=sys.modules['ankle'].exosuit
    j0,j1=mounts[0].ankle,mounts[1].ankle
    idx=[m.jnt_qposadr[j0],m.jnt_qposadr[j1]]
    dof=[m.jnt_dofadr[j0],m.jnt_dofadr[j1]]
    if not fixed:
        d.qpos[idx]=q;d.qvel[dof]=(q1-q)/h
        mj.mj_kinematics(m,d);mj.mj_comPos(m,d)
    before=d.qpos.copy()
    delta,rows,candidate=ex.generalized_forces(m,d,mounts,cmd,stroke_mm=state,dt_s=h)
    d.qfrc_applied[:]=delta
    saved=[]
    for j,t in enumerate(mounts):
        r=rows[t.side]
        force=r['foot_force_N'];ox,oy,oz=r['B_m']-d.xanchor[t.ankle]
        a,b,c=d.xaxis[t.ankle];x,y,z=force
        tau=a*(oy*z-oz*y)+b*(oz*x-ox*z)+c*(ox*y-oy*x)
        both=r['shank_force_N']+force
        unit=(r['A_m']-r['B_m'])/(.001*r['span_mm'])
        align=float(np.linalg.norm(force-r['total_N']*unit))
        saved.append((tau,(both@both)**.5,align))
    if not fixed:d.qpos[idx]=q1
    if v=='14':candidate=ex.finish_interval(m,d,mounts,rows,before,h)
    record=[]
    for j,t in enumerate(mounts):
        r=rows[t.side];torque=d.qfrc_applied[dof[j]]
        cross,pair,align=saved[j]
        L,arm=geometry(float(q[j]));endL,_=geometry(float(q1[j]));dl=endL-L
        dq=float(q1[j]-q[j]);pred=-arm*dq*1000
        x=L-t.rest_mm;req=float(cmd[j]);F=r['total_N']
        st=r['stroke_mm'];rate=r['stroke_rate_mm_s'];extra=0.
        if v=='14':
            prev,loaded,base=map(float,state[j])
            target=min(.3*t.rest_mm,max(0.,-x-pred)+req/2) if req else 0.
            low=max(0.,prev-500*h);high=min(.3*t.rest_mm,prev+300*h)
            proposed=max(low,min(high,target))
            ref,_,_=unilateral(x,x+pred,base,h)
            f,_,_=unilateral(x+prev,x+pred+st,loaded,h)
            measured,cuff,loss=unilateral(x+prev,x+dl+st,loaded,h)
            _,b,_=unilateral(x,x+dl,base,h)
            U0=.001*max(x+prev,loaded,0.)**2;du=.001*cuff*cuff-U0
            if req and proposed>low and unilateral(x+prev,x+pred+proposed,loaded,h)[0]>ref+req+1e-10:
                a,bb=low,proposed
                for _ in range(40):
                    test=(a+bb)/2
                    if unilateral(x+prev,x+pred+test,loaded,h)[0]<=ref+req:a=test
                    else:bb=test
                proposed=a
            expected_active=min(100.,max(0.,f-ref))
            ferr=max(abs(F-f),abs(measured-r['line_avg_N']),abs(expected_active-r['active_N']))
            serr=max(abs(st-proposed),abs(cuff-r['cuff_mm']),abs(b-r['baseline_mm']),abs(max(0.,cuff-x-dl-st)-r['slack_mm']))
            motor=measured*(st-prev)*.001
            driveerr=max(abs(motor-r['actuator_J']),abs(du-r['storage_change_J']),abs(loss-r['loss_J']),abs(torque*dq-r['bone_J']))
            boundary=-measured*dl*.001
        else:
            prev=float(state[j])
            target=min(.3*t.rest_mm,max(0.,req/4-x)) if req else 0.
            proposed=max(prev-500*h,min(prev+300*h,target))
            f=min(100.,max(0.,4*(x+proposed)));ref=min(100.,max(0.,4*x))
            ferr=max(abs(f-F),abs(r['active_N']-f+ref));cuff=f/4
            serr=max(abs(st-proposed),abs(cuff-r['cuff_mm']),abs(max(0.,-x-st)-r['slack_mm']))
            U0=legacy_U(x+prev);du=legacy_U(x+dl+st)-U0
            extra=.1*(max(0.,x+dl+st-25)-max(0.,x+prev-25))
            # Exact line integral of the clipped old constitutive curve. Additional cap area
            # is explicitly separated from the storage reported by the legacy package.
            dx=dl+st-prev
            measured=du*1000/dx if abs(dx)>1e-8 else f
            motor=measured*(st-prev)*.001;boundary=-measured*dl*.001
            driveerr=loss=0.
        terr=max(abs(cross-torque),abs(arm*F-torque),abs(r['tau_Nm']-torque))
        record.append((q[j],req,F,r['active_N'],r['passive_N'],r.get('reference_N',ref),torque,
            r['cuff_mm'],st,r['slack_mm'],rate,r.get('overload_N',0.),r['rate_limited'],r['range_limited'],r.get('force_limited',0),
            r['span_mm'],arm,du,loss,motor,torque*dq,boundary,max(0.,-du),ferr,terr,pair,abs(L-r['span_mm']),
            max(serr,abs(target-r['target_stroke_mm'])),abs(motor-boundary-du-loss),r['excess_mm'],0.,torque*dq,U0,extra,measured,
            driveerr,align,abs(ref-r.get('reference_N',r['passive_N'])),target))
    return candidate,record
def diagnostic(y,v,c):
    assert np.isfinite(y).all() and y.shape[-1]==len(MC)
    def a(f):return y[...,N[f]]
    force=a('total_N');active=a('active_N');tau=a('torque_Nm')
    allowed=np.maximum(.1,.01*abs(force));tallowed=np.maximum(.05,.02*abs(tau))
    st=a('stroke_mm');rate=a('rate_mm_s')
    bad=(st< -1e-8)|(st>np.asarray(c)+1e-8)|(rate>300+1e-8)|(rate< -500-1e-8)|(force< -1e-8)|(active<-.01)|(active>100.01)|((force>1e-8)&(tau>=0))|(a('slack_mm')< -1e-8)|(a('cuff_mm')< -1e-8)|(a('align_err_N')>1e-7)
    if v=='11':bad|=force>100.00000001
    return dict(samples=int(force.size),bad=int(bad.sum()),peak=force.max(),active_max=active.max(),active_min=active.min(),
        pair=a('pair_N').max(),force_error=a('force_err_N').max(),torque_error=a('torque_err_Nm').max(),reference_error=a('ref_err_N').max(),
        force_bad=int((a('force_err_N')>allowed).sum()),torque_bad=int((a('torque_err_Nm')>tallowed).sum()),
        state_mm=a('state_err_mm').max(),geometry_mm=a('geometry_err_mm').max(),balance_J=a('energy_err_J').max(),work_error=a('drive_err_J').max(),
        align_error=a('align_err_N').max())
def setup(v):
    an,demo,ex=load(v)
    m=an.assemble(ex.read_config());mounts=an.bind_pair(m,ex.read_config())
    d=an.poses(m)[1];d.qvel.fill(0.);d.qacc.fill(0.)
    for t in mounts:
        assert np.allclose(m.jnt_axis[t.ankle],[0,0,1],atol=1e-12,rtol=0)
        assert abs(t.rest_mm-geometry(float(d.qpos[m.jnt_qposadr[t.ankle]]))[0]-(10 if v=='14' else 0))<1e-8
    return m,d,mounts,ex
def static(v,num,out,progress=None,smoke=False):
    m,d,mt,ex=setup(v);cfg=P['static'];degree=cfg['angles'][num]
    qi=[m.jnt_qposadr[t.ankle] for t in mt]
    if degree!='stand':
        for t in mt:d.qpos[m.jnt_qposadr[t.ankle]]=np.clip(math.radians(degree),*m.jnt_range[t.ankle])
    mj.mj_forward(m,d);q=d.qpos[qi].copy()
    rows=[];segments=[];offset=0
    for name,seq in [('sweep',cfg['sequence']),('p40',[0.,40.,0.]),('p100',[0.,100.,0.])]:
        state=ex.reset_stroke()
        assert not state.any()
        for step,req in enumerate(seq):
            u=np.full(2,float(req));chunk=[];stable=False
            for sec in range(1,6):
                for _ in range(3 if smoke else 1200):
                    state,sample=measure(v,m,d,mt,state,q,q,u,DT,True)
                    chunk.append(sample)
                tail=np.array(chunk[-240:])[:,:,[2,3,4,7,8]]
                stable=bool(np.ptp(tail,axis=0).max()<=.001)
                if progress:progress((offset+len(chunk))*DT)
                if stable or smoke:break
            segments.append(dict(trial=name,step=step,request=req,start=offset,end=offset+len(chunk),stable=stable))
            rows+=chunk;offset+=len(chunk)
    a=np.asarray(rows)
    result=dict(v=v,angle=degree,actual_deg=np.degrees(q),rest=[t.rest_mm for t in mt],segments=segments,seconds=len(a)*DT,
        audit=diagnostic(a,v,[.3*t.rest_mm for t in mt]))
    if out:compressed(out,data=a,columns=np.array(MC))
    return result
def phases(hit):
    y=np.full((108000,2),-1.)
    for j in range(2):
        times=np.flatnonzero(hit[:,j])*24
        for lo,hi in zip(times,times[1:]):
            if lo>=12000 and .55<=(hi-lo)*DT<=1.8:y[lo:hi,j]=np.arange(hi-lo)/(hi-lo)
    return y
def dynamic(v,key,profile,out,progress=None,count=None):
    m,d,mt,ex=setup(v)
    with np.load('inputs/'+key+'.npz') as z:
        q=z['q'];p=phases(z['hit'])
        assert arr(z['hit'])==read('inputs/paths.json')[key]['events']
    up=(p>=.30)&(p<.425);down=(p>=.425)&(p<.55)
    u={'zero':0.*p,'repeat':0.*p,'phase':40.*(up|down),'constant':np.full_like(p,40.),'hold':100.*(up|down),'release':100.*up,'capacity':np.full_like(p,100.)}[profile]
    state=ex.reset_stroke();a=np.empty((count or len(p),2,len(MC)))
    branch=profile in ('hold','release');new=up&~np.roll(up,1,axis=0)
    clones=0;dist=0.
    for i in range(len(a)):
        if branch:
            for j in (0,1):
                if new[i,j]:
                    old=state[j].copy()
                    if v=='14':state[j]=(0.,state[j,2],state[j,2])
                    else:state[j]=0.
                    dist=max(dist,float(np.max(abs(state[j]-old))));clones+=1
        state,r=measure(v,m,d,mt,state,q[i],q[i+1],u[i],DT)
        a[i]=r
        if progress and i%2400==0:progress(i*DT)
    audit=diagnostic(a,v,[.3*t.rest_mm for t in mt])
    if key=='A0':
        with np.load('inputs/A0.npz') as z:
            audit['span_lock_mm']=abs(a[:,:,15]-z['span'][:len(a)]).max()
            if v=='11' and profile=='zero':audit['replay_N']=abs(a[:,:,2]-z['force'][:len(a)]).max()
    if out:
        # Retain both sides for every interval. Fast deterministic repeat is compared point by point.
        if profile=='repeat':compressed(out,force=a[:,:,2])
        else:compressed(out,data=a,columns=np.array(MC),phase=p[:len(a)])
    return dict(v=v,source=key,profile=profile,audit=audit,seconds=len(a)*DT,clones=clones,max_clone_difference_mm=dist,
        net=[dict(applied_J=z[:,20].sum(),boundary_J=z[:,21].sum(),loss_J=z[:,18].sum(),delta_U_J=z[:,17].sum(),motor_J=z[:,19].sum(),cap_extra_J=z[:,33].sum(),U_start=z[0,32],
             residual_J=(z[:,19]-z[:,20]-z[:,17]-z[:,18]).sum()) for z in a.transpose(1,0,2)])
def convergence(v,key,mult,out,progress=None):
    """Passive prescribed motion, same raw motion knots, refined angular subdivisions."""
    an,demo,ex=load(v)
    with np.load('inputs/'+key+'.npz') as z:q=z['q']
    h=DT/mult
    with np.load('inputs/'+key+'.npz') as z:
        hit=z['hit']
    rest=geometry(-.0143)[0]+(10. if v=='14' else 0.)
    data=np.zeros((2,108000,4))
    for j in range(2):
        previous=0.
        for i,(x,b) in enumerate(zip(q[:-1,j],q[1:,j])):
            dq=float(b-x)/mult
            for a in range(mult):
                theta=x+a*dq;L,arm=geometry(theta);Lend,_=geometry(theta+dq);dl=Lend-L
                start=L-rest;end=Lend-rest
                if v=='14':
                    f,_,_=unilateral(start,start-arm*dq*1000,previous,h)
                    measured,cuff,loss=unilateral(start,end,previous,h)
                    du=.001*(cuff**2-max(start,previous,0.)**2)
                    previous=cuff
                else:
                    f=min(100.,max(0.,4*start));du=legacy_U(end)-legacy_U(start);loss=0.
                    measured=du*1000/dl if abs(dl)>1e-8 else f
                data[j,i]+=(f*arm*dq,-measured*dl*.001,du,loss)
            if progress and i%6000==0:progress((j*108000+i)*DT*.5)
    compressed(out,energy=data,columns=np.array(['bone_J','boundary_J','storage_J','loss_J']))
    return dict(v=v,path=key,subdivision=mult,sides=data.sum(axis=1),seconds=90)
