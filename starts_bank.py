"""Extract full ipsilateral gait cycles from passive diagnostic episodes."""
import argparse
from hashlib import sha256
import json
import multiprocessing as mp
from pathlib import Path
import numpy as np
from walker import Walker, actor, HZ, TARGET, forward

# Reserve the end of the source reference for independent episodes.
BOUNDS = {'train':(100,3000),'dev':(3100,3550),'heldout':(3650,4480)}


def initialize(config):
    global w, opt
    opt = config
    w = Walker()
    w.human = actor(opt.human)
    w.target = opt.input_speed


def collect(frame):
    w.reset(frame,1.25,opt.align)
    legs = [[],[]]
    off = [0,0]
    archive = []
    cycles = []
    for k in range(opt.seconds*HZ):
        state = w.save()
        feet = w.feet()
        x = w.d.qpos[w.x]
        vx = w.d.qvel[w.dx]
        archive.append((state,w.hist.copy(),w.obs(),x,vx))
        for j in range(2):
            if not feet[j]:
                off[j] += 1
            elif off[j]>=4:
                if not legs[j] or k-legs[j][-1]>=18:
                    legs[j].append(k)
                off[j] = 0
            else:
                off[j] = 0
        if w.step():
            break
    for start,end in zip(legs[0],legs[0][1:]):
        if start<40 or end+25>=w.k or not any(start<t<end for t in legs[1]):
            continue
        dist = archive[end][3]-archive[start][3]
        duration = (end-start)/HZ
        if not (.6<=duration<=1.8 and .55<=dist/duration<=1.4):
            continue
        # Preserve contiguous boundary states of each full stride. Choose a
        # deterministic in-stride phase without testing any active policy.
        idx = start+(frame*17+start*7)%(end-start)
        state,hist,obs,x,vx = archive[idx]
        if x>6.0:
            continue
        cycles.append(dict(state=state,history=hist,obs=obs,
            phase=(frame+idx*TARGET/1.28)%w.length,source=frame,tick=idx,
            fraction=(idx-start)/(end-start),start=start,end=end,vx=vx,
            stride_speed=dist/duration,trace=np.stack([a[0] for a in archive[start:end+1]])))
    audit = dict(source=frame,duration=w.elapsed,speed=w.distance()/w.elapsed,
                 fell=bool(w.fall),touches=legs,cycles=len(cycles))
    return cycles,audit


def write(out,records,opt):
    if not records:
        raise RuntimeError('No eligible full strides in these diagnostic episodes')
    traces = [r.pop('trace') for r in records]
    arrays = {key:np.stack([r[key] for r in records]) for key in records[0]}
    arrays.update(split=np.array([opt.split]*len(records)),
                  human_sha=np.array(sha256(opt.human.read_bytes()).hexdigest()),
                  input_speed=np.array(opt.input_speed),stride_states=np.concatenate(traces),
                  offsets=np.cumsum([0]+list(map(len,traces))))
    tmp = out.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,**arrays)
    tmp.replace(out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('human',type=Path)
    p.add_argument('split',choices=BOUNDS)
    p.add_argument('out',type=Path)
    p.add_argument('--input-speed',type=float,default=1.25)
    p.add_argument('--align',action='store_true')
    p.add_argument('--workers',type=int,default=8)
    p.add_argument('--seconds',type=int,default=9)
    p.add_argument('--count',type=int)
    p.add_argument('--sources',type=int,default=128)
    opt = p.parse_args()
    count = opt.count or dict(train=81,dev=6,heldout=30)[opt.split]
    opt.out.parent.mkdir(parents=True,exist_ok=True)
    if opt.out.exists():
        with np.load(opt.out,allow_pickle=False) as z:
            assert z['human_sha']==sha256(opt.human.read_bytes()).hexdigest()
            assert set(z['split'])=={opt.split} and z['input_speed']==opt.input_speed
            if len(z['state'])>=count:
                print('reusing',opt.out,len(z['state']))
                return
    frames = np.random.default_rng(5601).permutation(np.arange(*BOUNDS[opt.split]))
    records = []
    initialize(opt)
    with opt.out.with_suffix('.jsonl').open('w') as f, mp.get_context('fork').Pool(opt.workers) as pool:
        for i in range(0,min(opt.sources,len(frames)),opt.workers):
            jobs = list(map(int,frames[i:i+opt.workers]))
            for cycles,audit in pool.map(collect,jobs):
                print(json.dumps(audit),file=f,flush=True)
                records.extend(cycles if opt.split=='train' else cycles[:1])
            if len(records)>=count:
                break
    records = records[:count]
    write(opt.out,records,opt)
    print(opt.split,len(records),'strides',len(set(r['source'] for r in records)),
          'sources; mean speed',np.mean([r['stride_speed'] for r in records]))
    if len(records)<count:
        raise RuntimeError(f'partial bank saved ({len(records)}/{count})')

if __name__=='__main__':
    main()
