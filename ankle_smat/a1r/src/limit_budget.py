"""Inspect passive joint stop and actuator torques on actual, unmodified training steps."""
from host_gate import require_worker
require_worker()
from knee_feedback import *
import muscle_axis as axes
def separate(e):
    m=e.m;d=e.d;J,N,_=axes.Jacobian(d)
    nd=d.nefc
    limits=(d.efc_type[:nd]==int(mj.mjtConstraint.mjCNSTR_LIMIT_JOINT))
    joint=limits&np.isin(d.efc_id[:nd],[11,28])
    contact=(d.efc_type[:nd]>=int(mj.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS))
    def project(mask):
        y=np.empty(m.nv)
        mj.mj_mulJacTVec(m,d,y,np.where(mask,d.efc_force[:nd],0.))
        return (N.T@y)[1::4]
    q=project(joint);f=project(contact);other=project(~(joint|contact))
    joint_sum=(N.T@d.qfrc_constraint)[1::4]
    np.testing.assert_allclose(q+f+other,joint_sum,atol=2.e-7,rtol=1.e-8)
    muscles=axes.two_legs(J*d.actuator_force[:,None])[:,1,:]
    np.testing.assert_allclose(muscles.sum(1),(N.T@d.qfrc_actuator)[1::4],atol=1.e-7)
    free=(N.T@(d.qfrc_passive-d.qfrc_bias))[1::4]
    # Report passive stops and contacts separately. Stop torque here is a measured reaction, not a command.
    return np.column_stack([-np.degrees(d.qpos[[11,28]]),q,f,other,free,muscles.sum(1),muscles,d.act.reshape(2,13)])
def measure_case(job):
    w,i=job;w=align(w)
    assert i in read('queue/stride.json')['normal']
    e=sim();restore(e,i);feet=foot_ids(e.m);net=load()[1].actor
    force=[];notes=[]
    assert e.bank is bank('train') and e.suit is None
    for it in range(550):
        force.append(vertical(e.m,e.d,feet));notes.append(separate(e))
        checked_step(e,net(w,obs(e)))
        if e.fell or e.min_gap<-1.e-8:break
    phase=cycles(dict(force=np.asarray(force)));phase[:85]=np.nan
    rows=dict(split='train',i=i,mask=arr(bank('train')['state'][i]),ticks=e.tick,nsub=round(e.d.time/DT),ok=bool(e.tick==550 and not e.fell and e.min_gap>=-1.e-8),gap=e.min_gap)
    return rows,phase,np.stack(notes)
def scan(tag):
    assert require_worker() in ('A','B') and tag in ['cycle-A-00154','cycle-B-00055']
    path=Path('servers',tag[6],'output/candidates',tag,'latest.npz');w=weights(path)
    out=Path('logs','muscle-'+tag)
    t=read(out/'summary.json');assert t['source']==sha('src/knee_feedback.py') and t['definition']==sha('src/yield_profile.py')
    assert t['policy']==sha(path) and t['trials']==sha(out/'basis.npz') and not t['ppo'] and t['split']=='train'
    if (out/'budget.json').exists():return
    with np.load(out/'basis.npz') as z:
        modified=apply(w,z['beta'],z['trials'][33])
        np.testing.assert_array_equal(z['trials'][33],np.eye(34)[22]*1.64)
    with concurrent.futures.ProcessPoolExecutor(5,mp_context=multiprocessing.get_context('fork'),initializer=init_worker) as pool:
        runs=list(pool.map(measure_case,[(a,i) for a in (w,modified) for i in t['ids']]))
    count=len(t['ids']);matched=[i for i in range(count) if runs[i][0]['ok'] and runs[i+count][0]['ok']]
    print(tag,'paired',len(matched))
    assert matched
    keep=[];results=[]
    for m in (0,1):
        a=np.concatenate([np.column_stack([p.reshape(-1),x.reshape(-1,x.shape[-1])]) for r,p,x in [runs[i+count*m] for i in matched]])
        data=a[np.isfinite(a[:,0])];keep.append(data)
        values=[]
        for left,right in [(0,.1),(.10,.25),(.25,.46),(.46,.58),(.58,.74),(.74,.92),(.92,1.)]:
            u=data[(data[:,0]>=left)&(data[:,0]<right),1:]
            mean=u.mean(0);peak=np.mean(abs(u[:,1])>.5)
            values.append(dict(span=[left,right],n=len(u),angle=mean[0],limit=mean[1],ground=mean[2],other=mean[3],free=mean[4],net=mean[5],sources=mean[6:19],activation=mean[19:32],pressed=peak))
            if left in (.1,.25):print(m,left,len(u),round(peak,3),np.round(mean[:6],2),np.round(mean[[8,9,14,15,16]],2),np.round(mean[[27,28]],3))
        results.append(values)
    compressed(out/'budget.npz',base=keep[0],inhibited=keep[1])
    put(out/'budget.json',dict(source=sha('src/limit_budget.py'),input=sha(out/'summary.json'),signals=sha(out/'budget.npz'),matched=[t['ids'][j] for j in matched],rows=[r for r,p,x in runs],
          split='train',tag=tag,policy=sha(path),phases=results,scope='A1-R',platform=H,physical=sum(r['nsub'] for r,p,x in runs),ppo=False))
if __name__=='__main__':
    for tag in sys.argv[1:]:scan(tag)
