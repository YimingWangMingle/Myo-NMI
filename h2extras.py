"""Restore only missing auxiliary traces and require bit-identical trajectory digests.
These are technical reruns, never counted as new study samples.
"""
from h2core import *
from h2run import save_npz
import multiprocessing as mp

def restore(record):
    row,src,short=record
    ident=src['id']
    p=R/'pre_traces'/(('smoke-' if short else 'period-')+ident)
    p.mkdir(parents=True,exist_ok=True)
    trace=p/'trace.npz'
    if (p/'ok').is_file() and trace.is_file() and sha(trace)==(p/'ok').read_text():
        assert get(p/'proof.json')['trajectory']==src['trajectory']
        return 'cache'
    cfg=get(R/'wave.json') if short else dict(period=1.,sign=1)
    v,t=sim(dict(row,**labels(src['cap'],src['ctl'])),cfg,1100 if short else 4500,True)
    for k in ('id','trajectory','prefix','steps','motor','gap','seconds','J','source','passed','fall'):
        assert v[k]==src[k],(ident,k)
    save_npz(trace,t)
    put(p/'proof.json',dict(original=hashobj(src),host=H,trajectory=v['trajectory'],time=v['elapsed'],
                            trace_sha=sha(trace),exact=True))
    put(p/'ok',sha(trace))
    return 'repaired'
def main():
    active()
    q=R/'pre'
    ix={r['index']:r for r in get(R/'sources.json') if r['split']=='train'}
    jobs=[]
    for f in sorted(q.glob('*.json')):
        short=f.name.startswith('smoke-')
        src=get(f) if short else get(f)['metrics']
        assert src['split']=='train'
        jobs.append((ix[src['index']],src,short))
    assert len(jobs)==40
    with mp.Pool(N,init) as pool:res=pool.map(restore,jobs,chunksize=1)
    put(R/'auxiliary.json',dict(repaired=res.count('repaired'),cached=res.count('cache'),total=len(jobs)))
    print('auxiliary trace verification',len(jobs),flush=True)
if __name__=='__main__':main()

