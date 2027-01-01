"""Separate ground-contact contributions from normal, tangential and rotational components in world coordinates."""
from host_gate import require_worker
require_worker()
from limit_budget import *
def attribution(e,feet):
    m,d=e.m,e.d
    N=axes.tangent(d)[:,[1,5]]
    Q=np.zeros((2,6));wrench=np.empty(6)
    for no,c in enumerate(d.contact):
        a,b=c.geom
        if a in feet and m.body_weldid[m.geom_bodyid[b]]==0:foot,direction=a,-1.
        elif b in feet and m.body_weldid[m.geom_bodyid[a]]==0:foot,direction=b,1.
        else:continue
        leg=feet[foot];id0=m.geom_bodyid[foot]
        mj.mj_contactForce(m,d,no,wrench)
        F=(direction*wrench.reshape(2,3))@c.frame.reshape(3,3)
        jp=np.zeros((3,m.nv));jr=np.zeros_like(jp)
        mj.mj_jac(m,d,jp,jr,c.pos,id0)
        torques=(jp@N[:,leg])*F[0]
        angular=(jr@N[:,leg])@F[1]
        Q[leg]+=[*torques,angular,F[0,2],F[0,0]]
    # Independently project the raw generalized contact force onto the same generalized knee axes.
    u=np.zeros(m.nv);mask=d.efc_type==int(mj.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS)
    mask|=d.efc_type>int(mj.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS)
    mj.mj_mulJacTVec(m,d,u,np.where(mask,d.efc_force,0.))
    np.testing.assert_allclose(N.T@u,Q[:,:4].sum(1),rtol=2.e-8,atol=1.e-6)
    np.testing.assert_allclose(Q[:,4],vertical(m,d,feet),rtol=1.e-9,atol=1.e-7)
    return Q
def limit(e):
    d=e.d
    cond=d.efc_type==int(mj.mjtConstraint.mjCNSTR_LIMIT_JOINT)
    idx=d.efc_id[cond];values=d.efc_force[cond]
    return np.array([values[idx==j].sum() for j in (11,28)])
def sweep_moment(job):
    w,i=job;w=align(w)
    assert i in read('queue/stride.json')['normal']
    e=sim();restore(e,i);feet=foot_ids(e.m);net=load()[1].actor
    assert e.bank is bank('train') and e.suit is None
    rows=[]
    for it in range(432):
        q=attribution(e,feet)
        a=np.degrees(e.d.qpos[[6,11,12,23,28,29]].reshape(2,3))*[1,-1,1]
        z=limit(e)
        if it%5==0:
            v=separate(e)
            np.testing.assert_allclose(abs(v[:,1]),z,atol=1.e-7)
            np.testing.assert_allclose(v[:,2],q[:,:4].sum(1),atol=1.e-7)
        rows.append(np.column_stack([q,a,z]))
        checked_step(e,net(w,obs(e)))
        if e.fell or e.min_gap<-1.e-8:break
    x=np.stack(rows)
    r=dict(i=i,split='train',state=arr(e.bank['state'][i]),nsub=round(e.d.time/DT),ok=bool(e.tick==432 and not e.fell and e.min_gap>=-1.e-8))
    phase=cycles(dict(force=x[:,:,4]));phase[:85]=np.nan
    return r,np.c_[phase.ravel(),x.reshape(-1,x.shape[2])]
def moments(tag):
    assert require_worker() in ('A','B') and tag in ['cycle-A-00154','cycle-B-00055']
    p=Path('servers',tag[6],'output/candidates',tag,'latest.npz');w=weights(p)
    out=Path('logs','muscle-'+tag)
    t=read(out/'budget.json')
    assert t['source']==sha('src/limit_budget.py') and t['policy']==sha(p)
    if (out/'foot.json').exists():return
    with concurrent.futures.ProcessPoolExecutor(5,mp_context=multiprocessing.get_context('fork'),initializer=init_worker) as pool:
        rows=list(pool.map(sweep_moment,[(w,i) for i in t['matched']]))
    assert all(r['ok'] for r,x in rows)
    data=np.concatenate([x[np.isfinite(x[:,0])] for r,x in rows])
    windows=[]
    for a,b in [(0.,.1),(.1,.25),(.25,.46),(.46,.58),(.58,.74)]:
        u=data[(data[:,0]>=a)&(data[:,0]<b),1:]
        q=u.mean(0);arm=q[2]/q[4]*1000. if q[4]>1. else None
        windows.append(dict(start=a,end=b,count=len(u),average=q,vertical_arm_mm=arm))
        print(tag,a,np.round(q,2),None if arm is None else round(arm,2))
    compressed(out/'foot.npz',wave=data)
    put(out/'foot.json',dict(source=sha('src/foot_moment.py'),policy=sha(p),data=sha(out/'foot.npz'),ref=sha(out/'budget.json'),split='train',tag=tag,
           profiles=windows,checks=[r for r,x in rows],physical=sum(r['nsub'] for r,x in rows),ppo=False))
if __name__=='__main__':
    for name in sys.argv[1:]:moments(name)
