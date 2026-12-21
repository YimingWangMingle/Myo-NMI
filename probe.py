"""Official passive starts and a short worker scaling check, without rendering."""
import argparse
import json
import multiprocessing as mp
import time
import numpy as np
from walker import Walker, mj

def examine(job):
    frame,align,v,target,seconds = job
    w = instance
    w.reset(frame,v,align)
    w.target = target
    low = 2.
    peak = np.zeros(2)
    lim = slide = 0.
    contacts = set()
    first = []
    for k in range(seconds*50):
        fall = w.step()
        low = min(w.out[0],low)
        peak = np.maximum(peak,w.out[1:3])
        slide = max(slide,*w.out[6:8])
        lim = max(lim,w.out[5])
        if k%5==0:
            for c in w.d.contact:
                bodies = tuple(w.m.body(w.m.geom_bodyid[i]).name for i in c.geom)
                if any('hippo' in s.lower() or 'arm' in s for s in bodies):
                    contacts.add(bodies)
        if k<2:
            first.append([w.d.qpos[w.y],*w.d.sensordata[w.h.si],*w.d.qpos[w.hp],*w.out[1:3]])
        if fall:
            break
    return dict(frame=int(frame),align=align,v=v,target=target,steps=w.k,time=w.elapsed,
                speed=w.distance()/w.elapsed,low=low,peak=peak.tolist(),slide=slide,
                hinge=lim,contacts=sorted(contacts),first=first,fall=bool(w.fall))

def init():
    global instance
    instance = Walker()

def run():
    parser = argparse.ArgumentParser()
    parser.add_argument('--bench',action='store_true')
    opt = parser.parse_args()
    init()
    w = instance
    ref = w.ref
    w.reset()
    print('mass(N), axes, hips, slides, dt',w.h.mg,w.ids,w.rom.tolist(),w.sp,w.m.opt.timestep)
    print('reference',w.length, np.round(ref['q_pelvis_tx'][::500],2),
          np.round(ref['dq_pelvis_tx'][::500],2),flush=True)
    ctx = mp.get_context('fork')
    if opt.bench:
        for n in [2,4,8]:
            jobs = [(i,False,1.25,1.25,5) for i in range(40)]
            with ctx.Pool(n) as workers:
                t = time.perf_counter()
                rows = workers.map(examine,jobs,chunksize=1)
                print(n,round(sum(r['steps'] for r in rows)/(time.perf_counter()-t)),'steps/s',flush=True)
        return
    with ctx.Pool(6) as workers, open('probe.jsonl','w') as f:
        for align,v,target in [(False,1.25,1.25),(True,1.25,1.25),(False,.9,.9),(False,1.25,.9)]:
            jobs = [(i,align,v,target,8) for i in [0,10,20,30,40,50]]
            rows = workers.map(examine,jobs,chunksize=1)
            for row in rows:
                print(json.dumps(row),file=f,flush=True)
            print(align,v,target,'duration',np.round([r['time'] for r in rows],2),
                  'v',np.round([r['speed'] for r in rows],2),
                  'gap',round(max(max(r['peak']) for r in rows),1),
                  'hinge',max(r['hinge'] for r in rows),flush=True)
        jobs = [(i,False,1.25,1.25,12) for i in range(100,1800,11) if ref['dq_pelvis_tx'][i]>.2]
        rows = workers.map(examine,jobs,chunksize=1)
        for row in rows:
            print(json.dumps(row),file=f)
        print('training starts',len(rows),np.percentile([r['time'] for r in rows],[25,50,75,95,100]))
        for r in sorted(rows,key=lambda r:-r['time'])[:3]:
            print(r['frame'],round(r['time'],2),round(r['speed'],3),np.round(r['peak'],2),r['contacts'][:4])

if __name__=='__main__':
    run()
