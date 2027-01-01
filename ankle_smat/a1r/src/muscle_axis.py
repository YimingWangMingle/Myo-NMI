"""Local recruitment directions for offline training. Project through the model's active joint equalities."""
from host_gate import require_worker
require_worker()
from toe_release import *
from load_response import _original_sweep
@lru_cache(None)
def metadata():
    m=sim().m
    axes=np.array([m.joint(j+'_'+side).dofadr[0] for side in 'rl' for j in ('hip_flexion','knee_angle','ankle_angle','mtp_angle')])
    assert not m.actuator_forcelimited.any()
    assert m.nv==m.nq==60 and m.neq==28 and (m.eq_type==mj.mjtEq.mjEQ_JOINT).all()
    dep=m.jnt_dofadr[m.eq_obj1id];drivers=m.jnt_dofadr[m.eq_obj2id]
    assert not set(dep)&set(drivers) and not set(dep)&set(axes)
    assert np.array_equal(axes,[6,11,12,13,23,28,29,30])
    return m,axes,dep,drivers
def tangent(d):
    m,axes,dep,drivers=metadata()
    assert d.ne==28 and mj.mj_isSparse(m) and np.array_equal(d.efc_id[:d.ne],np.arange(28))
    rows=np.repeat(np.arange(d.ne),d.efc_J_rownnz[:d.ne])
    E=np.zeros((d.ne,m.nv));E[rows,d.efc_J_colind[:len(rows)]]=d.efc_J[:len(rows)]
    N=np.eye(m.nv)[:,axes]
    D=E[:,dep]
    assert np.array_equal(D,np.eye(d.ne))
    N[dep]=-(E@N)
    assert np.max(abs(E@N))<1.e-12
    return N
def Jacobian(d):
    m,axes,dep,drivers=metadata()
    N=tangent(d)
    moment=np.zeros((m.nu,m.nv))
    row=np.repeat(np.arange(m.nu),d.moment_rownnz)
    moment[row,d.moment_colind[:len(row)]]=d.actuator_moment[:len(row)]
    return moment@N,N,moment[:,axes]
def gains(d,isometric):
    m=metadata()[0]
    return np.array([mj.mju_muscleGain(d.actuator_length[i],0. if isometric else d.actuator_velocity[i],m.actuator_lengthrange[i],
              m.actuator_acc0[i],m.actuator_gainprm[i,:9]) for i in range(m.nu)])
def two_legs(M):
    assert np.max(np.abs(M[:13,4:]))<1e-10 and np.max(np.abs(M[13:,:4]))<1e-10
    return np.stack([M[:13,:4].T,M[13:,4:].T])
def proof(d):
    m=metadata()[0]
    J,N,raw=Jacobian(d);g=gains(d,False)
    bias=np.array([mj.mju_muscleBias(d.actuator_length[i],m.actuator_lengthrange[i],m.actuator_acc0[i],m.actuator_biasprm[i,:9]) for i in range(m.nu)])
    error=max(abs(g*d.act+bias-d.actuator_force))
    power=max(abs(J.T@d.actuator_force-N.T@d.qfrc_actuator))
    assert error<1.e-7 and power<1.e-7
    return dict(force=error,projection=power,reduced=two_legs(J*g[:,None]),uncoupled=two_legs(raw*g[:,None]),total=N.T@d.qfrc_actuator,raw=raw.T@d.actuator_force)
def measure_policy(name):
    assert require_worker() in ('A','B')
    p=Path('servers',name[6],'output/candidates',name,'latest.npz')
    w=weights(p);e=sim();m=e.m;d=e.d;feet=foot_ids(m);act=load()[1].actor
    ids=read('queue/stride.json')['normal'][:4];records=[];steps=0
    for j in ids:
        restore(e,j);rows=[];f=[]
        for i in range(410):
            checked_step(e,act(w,obs(e)))
            if e.fell or e.min_gap< -1.e-8:break
            rows.append(proof(d));f.append(vertical(m,d,feet))
        steps+=round(e.d.time/DT)
        if len(rows)!=410:continue
        hits=events(np.array(f))[1]
        for a in (0,1):
            t=np.flatnonzero(hits[:,a])
            for x,y in zip(t[:-1],t[1:]):
                if x<70 or not 33<=y-x<=89:continue
                for u in range(x,y):
                    r=rows[u];phase=(u-x)/(y-x)
                    records.append((phase,r['force'],r['projection'],r['reduced'][a],r['uncoupled'][a],r['total'][4*a+1],r['raw'][4*a+1]))
    phase,x,y,reduced,raw,tau,uncomp=[np.asarray(v) for v in zip(*records)]
    out=Path('logs',name+'-geometry')
    compressed(out.with_suffix('.npz'),phase=phase,reduced=reduced,uncoupled=raw,total=tau,raw=uncomp)
    put(out.with_suffix('.json'),dict(split='train',ids=ids,source=sha('src/muscle_axis.py'),model=sha(p),steps=steps,actual_samples=len(phase),force_error_N=max(x),
        projection_error_Nm=max(y),archive=sha(out.with_suffix('.npz'))))
    print(name,len(phase),max(x),max(y))
    for a,b in [(0,.15),(.15,.35),(.35,.48),(.48,.6),(.88,1)]:
        use=(phase>=a)&(phase<b)
        print(a,np.round([tau[use].mean(),uncomp[use].mean()],1),np.round(reduced[use,1].mean(0)[[2,3,8,9,10]],1),np.round(raw[use,1].mean(0)[[2,3,8,9,10]],1))
if __name__=='__main__':
    for name in sys.argv[1:]:measure_policy(name)
