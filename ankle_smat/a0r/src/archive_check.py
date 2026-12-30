"""Independent physical and trajectory checks. Idle cores only; never launch another rollout."""
from base import *
from resources import capacity,measure,pressure
from mechanics import MC,N,geometry
from concurrent.futures import ProcessPoolExecutor
from closed import PHYS
from pathlib import Path
import math
LOG=ROOT/'logs';work=ROOT/'out'/sha('protocol.yaml')
def audit(p):
    j=read(p);f=p.with_suffix('.npz');assert j['archive']==sha(f) and j['size']==f.stat().st_size
    r=j['result'];task=j['task']
    row=dict(key=p.stem,sha=j['archive'],valid=True,time=time.time())
    with np.load(f,allow_pickle=False) as z:
        if task[0]=='closed':
            n=r['nsub'];v=r['version']
            u=z['physics'];theta=u[:,:,0];T=z['time'];states=z['render'];q=z['qpos'];vel=z['qvel'];act=z['act']
            assert n==len(u) and len(states)==math.ceil(n/40)
            assert np.array_equal(u[:-1,:,1],theta[1:]) and np.isfinite(u).all()
            assert np.max(abs(q[:-1,[12,29]]-theta[::24]))<1e-6
            assert np.max(abs(theta[::40]-states[:,[12,29]]))<1e-6
            assert np.array_equal(states[::3,:60],q[:len(states[::3])*5:5])
            assert np.array_equal(states[::3,120:],act[:len(states[::3])*5:5])
            assert abs(T[-1]-n/1200)<1e-7 and len(T)==r['ticks']+1 and z['obs'].shape==(len(T),67)
            assert abs(z['act2_integral'].sum()-r['activation_integral'])<1e-9
            assert arr(z['action'])==r['action_hash'] and arr(q)==r['q_hash']
            assert r['reason'] in ('horizon','fall') and r['fall']==(r['reason']=='fall')
            hits=events(z['vgrf_N'])[1];assert np.array_equal(z['hit'],hits)
            assert rolling(hits,len(T)-1)==(r['both_5s'],r['alternating'])
            # Repeat stored-actor evaluation on the exact 67-dimensional observations.
            an,demo,ex=load(v)
            o=z['obs'];a=z['action']
            delta=max(float(np.max(abs(demo.actor(W,x)-y))) for x,y in zip(o[:-1],a[:-1]))
            assert delta<=1e-6;row.update(actor_error=delta,observations=len(a)-1)
            assert np.all(o[:,64]==np.float32(.9))
            c=z['command_N'][:-1];mode=r['mode'];ph=z['phase'][:-1]
            expected=40.*((ph>=.30)&(ph<.55)) if mode=='phase' else np.full_like(c,40 if mode=='constant' else 0)
            assert np.array_equal(c,expected)
            if mode in ('mass','bare'):assert u.shape[-1]==3
            else:
                assert list(z['columns'])==PHYS
                # Independent shank frame from archived angles, in double precision.
                ang=theta.astype(float)
                x=-94*np.cos(ang)+np.sin(ang);y=-94*np.sin(ang)-np.cos(ang)
                dx=-98-x;dy=248.9679979517378-y;length=np.hypot(dx,dy)
                moment=(x*dy-y*dx)*.001/length*u[:,:,4]
                error=abs(moment-u[:,:,3])
                row.update(torque_error_Nm=error.max(),geometry_error_mm=abs(length-u[:,:,9]).max())
                assert (error<=np.maximum(.05,.02*abs(moment))).all() and row['geometry_error_mm']<1e-4
            row.update(strict=r['strict'],cid=r['cid'],idx=r['index'],n=n,speed=r['speed_m_s'],wall_j=j['wall'])
        elif task[0] in ('dynamic','static'):
            if task[-1]=='repeat':
                assert np.isfinite(z['force']).all()
            else:
                q=z['data']
                assert list(z['columns'])==MC and q.size==r['audit']['samples']*len(MC) and np.isfinite(q).all()
                err=np.max(abs(q[:,:,2]-q[:,:,3]-q[:,:,4]))
                row['component_error_N']=err
                assert err<1e-7
        else:
            for k in z.files:
                if k=='columns':assert list(z[k])==['bone_J','boundary_J','storage_J','loss_J']
                else:assert np.isfinite(z[k]).all()
    put(LOG/'audit'/p.name,row)
def duty():
    import multiprocessing as mp
    n=capacity()['workers'];tasks={};completed={p.stem for p in (LOG/'audit').glob('*.json')}
    t0=last=time.monotonic();cpu=measure()[0]
    with ProcessPoolExecutor(n,mp_context=mp.get_context('forkserver'),max_tasks_per_child=1) as pool:
        while not (ROOT/'STOPPED_AFTER_A0R').exists() and time.time()+240<read('inputs/lease.json')['stop']:
            for k,f in list(tasks.items()):
                if f.done():f.result();completed.add(k);del tasks[k]
            j=read(LOG/'status.json')
            slots=max(0,n-len(j['active']))
            if slots:
                for p in sorted(work.glob('*.json')):
                    if len(tasks)>=slots:break
                    if p.stem not in completed and p.stem not in tasks:tasks[p.stem]=pool.submit(audit,p)
            done=(LOG/'finished.json').exists() and len(completed)==j['done']
            now=time.monotonic()
            if now-last>=60 or done:
                x,r=measure()
                # Linux forkserver children also account via resource when joined.
                with (LOG/'audit-cpu.jsonl').open('a') as f:f.write(json.dumps(dict(timestamp=time.time(),seconds=now-last,cpu_sec=x-cpu,capacity=n,live=len(tasks),completed=len(completed),**pressure()))+'\n')
                last=now;cpu=x
            if done:break
            time.sleep(.3 if slots else 1)
    put(LOG/'audit-done.json',dict(at=time.time(),files=len(completed),duration_s=time.monotonic()-t0))
if __name__=='__main__':
    with lock(LOG/'audit.lock'):duty()
