"""Screen deterministic passive gait from distinct development sources."""
import argparse
from pathlib import Path
import multiprocessing as mp
import numpy as np
from walker import Walker, actor


def run(task):
    model,frame,seconds = task
    w.human = actor(model)
    w.reset(int(frame))
    peak = 0.
    steady_peak = 0.
    for k in range(50*seconds):
        fell = w.step()
        peak = max(peak,*w.out[1:3])
        if k>=75:
            steady_peak = max(steady_peak,*w.out[1:3])
        if fell:
            break
    return [frame,w.elapsed,w.distance()/w.elapsed,peak,steady_peak,int(w.fall)]


def main():
    global w
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('models',type=Path,nargs='+')
    p.add_argument('--seconds',type=int,default=15)
    p.add_argument('--count',type=int,default=8)
    p.add_argument('--workers',type=int,default=8)
    cfg = p.parse_args()
    w = Walker()
    frames = np.random.default_rng(5601).permutation(np.arange(3100,3550))[:cfg.count]
    with mp.get_context('fork').Pool(cfg.workers) as pool:
        for model in cfg.models:
            path = model.with_suffix(f'.screen-{cfg.seconds}-{cfg.count}.csv')
            if not path.exists():
                data = np.array(pool.map(run,[(model,f,cfg.seconds) for f in frames],chunksize=1))
                np.savetxt(path,data,delimiter=',',header='frame,seconds,speed,peak,steady_peak,fall')
            data = np.loadtxt(path,delimiter=',',ndmin=2)
            mask = data[:,5]==0
            valid = mask&(abs(data[:,2]-.9)<=.09)&(data[:,4]<=50)
            print(model, 'complete',sum(mask),'eligible',sum(valid),'s',data[:,1].round(1),
                  'v',data[mask,2].round(3),'mm',data[mask,4].round(1),flush=True)


if __name__=='__main__':
    main()
