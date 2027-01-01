"""Check the stance stiffness hypothesis using training states and actuator moment arms."""
from host_gate import require_worker
require_worker()
from landing import *
def groups(m,d):
    k=np.array([m.joint('knee_angle_'+j).dofadr[0] for j in 'rl'])
    dense=np.zeros((m.nu,m.nv),dtype=np.float64)
    for i in range(m.nu):
        start=d.moment_rowadr[i];stop=start+d.moment_rownnz[i]
        dense[i,d.moment_colind[start:stop]]=d.actuator_moment[start:stop]
    assert np.max(abs((dense.T@d.actuator_force-d.qfrc_actuator)[k]))<1.e-7
    group=np.column_stack([np.sum((d.actuator_force[:,None]*dense[:,k])[np.r_[ix,ix+13]],axis=0) for ix in [np.array([2,3]),np.array([8,9]),np.array([10]),np.array([0,1,4,5,6,7,11,12])]])
    np.testing.assert_allclose(group.sum(1),d.qfrc_actuator[k],atol=1.e-7,rtol=0)
    return np.c_[group,d.qfrc_passive[k],d.qfrc_constraint[k],d.qfrc_bias[k]]
def sample(path,i,limit=640):
    e=sim();restore(e,i);m,d=e.m,e.d;w=weights(path);policy=load()[1].actor;feet=foot_ids(m)
    d0=d.time;tr=[];forces=[];cost=[]
    for _ in range(limit):
        a=policy(w,obs(e));checked_step(e,a)
        f=vertical(m,d,feet)
        tr.append(np.c_[-np.degrees(d.qpos[[11,28]]),f/e.mg,groups(m,d),d.act.reshape(2,13),d.ctrl.reshape(2,13)])
        forces.append(f);cost.append(e.min_gap)
        if e.min_gap< -1.e-8 or e.fell:break
    tr=np.array(tr);f=np.array(forces);seq=[];strike=events(f)[1]
    for j in range(2):
        t=np.flatnonzero(strike[:,j])
        for a,b in zip(t[:-1],t[1:]):
            if a<100 or not 34<=b-a<=85:continue
            seq.append([np.interp(np.linspace(a,b,101),np.arange(a,b+1),x) for x in tr[a:b+1,j,:].T])
    return dict(index=i,split='train',model=sha(path),steps=e.tick,physical=round((d.time-d0)/DT),complete=e.tick==limit,hard=min(cost)< -1e-8,cycles=len(seq)),np.array(seq)
def inspect(p,ids,out):
    data=[];rows=[]
    for i in ids:
        r,x=sample(p,i);rows.append(r)
        if r['complete'] and not r['hard'] and len(x):data.append(x)
    assert data
    arr0=np.concatenate(data);m=np.mean(arr0,axis=0)
    names=['knee','vertical','hamstrings','quadriceps','gastrocnemius','other','passive','constraint','bias']
    ch=[sim().m.actuator(i).name[:-2] for i in range(13)]
    names+=['act_'+q for q in ch]+['ctrl_'+q for q in ch]
    assert len(names)==m.shape[0]
    compressed(out.with_suffix('.npz'),signals=arr0,labels=names)
    put(out.with_suffix('.json'),dict(info=rows,archive=sha(out.with_suffix('.npz')),mean={n:t for n,t in zip(names,m)},steps=sum(x['physical'] for x in rows),cycles=len(arr0),platform=H))
    for k in (0,1,2,3,4,6,7,8,11,12,17,18):print(names[k],np.round(m[k,::10],2))
if __name__=='__main__':
    assert require_worker() in ('A','B')
    p=Path(sys.argv[1])
    assert p.is_relative_to('servers') or p.is_relative_to('inputs/policy') or p.is_relative_to('exchange/stride')
    inspect(p,[0,1,2,3,4],Path('logs','torque-'+sha(p)[:8]))
