"""Time real train-only unassisted starts. No parameter updates or selection."""
from host_gate import require_worker
require_worker()
from diagnose import *
def sample(job):
    i,seconds=job
    e=sim();e.reset(i);actor=load()[1].actor;z=np.zeros(2);feet=foot_ids(e.m)
    margin=clear(e.d.qpos);forces=[]
    for k in range(round(seconds*50)):
        u=actor(FROZEN,obs(e));e.step(u,z)
        forces.append(vertical(e.m,e.d,feet));margin=min(margin,clear(e.d.qpos))
        if e.fell:break
    return dict(train=i,actions=e.tick,min_grid_margin=margin,fall=e.fell,force_peak=np.max(forces),elapsed=e.d.time)
def bench():
    check()
    n=capacity()['workers'];res=[];i=0;t0=time.time()
    for k in sorted(set([max(1,n-2),n])):
        with concurrent.futures.ProcessPoolExecutor(k,mp_context=multiprocessing.get_context('fork')) as pool:
            warm=list(pool.map(sample,[(z,.25) for z in range(i,i+k)]));i+=k
            t=time.monotonic();rows=list(pool.map(sample,[(z,2.) for z in range(i,i+2*k)]));i+=2*k
            dt=time.monotonic()-t
        res.append(dict(slots=k,seconds=dt,steps_s=sum(w['actions'] for w in rows)/dt,records=rows,warm=warm))
    put(LOG/'benchmark.json',dict(t0=t0,t=time.time(),host=H,groups=res,worker_count=n))
if __name__=='__main__':bench()
