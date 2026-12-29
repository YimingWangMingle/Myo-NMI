"""Check temporally correlated muscle exploration in the identical training-start probe."""
from exploration import *
import exploration as ex
iid=draw
def correlated(i,j,span):
    noise=iid(i,j)
    if span<1:raise ValueError('span')
    decay=np.float32(np.exp(-1./span))
    amp=np.float32(np.sqrt(1.-float(decay)**2))
    # Stationary AR(1) with the same unit marginal variance and paired innovations.
    for n in range(1,len(noise)):noise[n]=decay*noise[n-1]+amp*noise[n]
    return noise
def one_probe(pair):
    span,task=pair
    original=ex.draw
    try:
        ex.draw=lambda i,j:correlated(i,j,span)
        return dict(ex.one(task),span=span)
    finally:ex.draw=original
def trials(data):
    if not data['train_only'] or data['ranked'] or data['code']!=sha(HERE/'exploration.py'):raise ValueError('wrong probe')
    assert len(data['rows'])==len(LEVELS)*TRIALS*14
    hard={r['index'] for r in data['rows'] if r['high_risk']}
    assert hard==set(data['proof']['high_risk'])
    return [(L,(r['index'],r['scale'],r['replicate'],r['high_risk'])) for L in (2,6) for r in data['rows']]
def main():
    if H!='A':raise ValueError('A only')
    verify_start();wait_peers()
    dest=HISTORY/'correlation.json'
    if dest.exists():
        assert read(dest)['code']==sha(__file__)
        return
    fp=HISTORY/'exploration.json'
    data=read(fp)
    ck=STAGE/'checkpoints/A'/NAME/'latest.pt'
    assert data['policy']==sha(ck.with_suffix('.npz')) and data['source']==sha(ck)
    sigma=np.asarray(data['std'],np.float32)
    tasks=trials(data);raw=STAGE/'support/A/correlation'
    rows=[]
    with ProcessPoolExecutor(min(6,capacity()['workers']),initializer=initialize,initargs=(sigma,)) as pool:
        for k in range(0,len(tasks),84):
            p=raw/f'shard-{k:04}.json'
            if not p.exists():
                wait_peers()
                rows1=list(pool.map(one_probe,tasks[k:k+84],chunksize=2))
                put(p,dict(signature=sha(__file__),base=sha(fp),rows=rows1))
            part=read(p)
            assert part['signature']==sha(__file__) and part['base']==sha(fp)
            rows.extend(part['rows'])
    assert [(r['span'],(r['index'],r['scale'],r['replicate'],r['high_risk'])) for r in rows]==tasks
    stats=[dict(group,span=L) for L in (2,6) for group in summarize([r for r in rows if r['span']==L])]
    put(dest,dict(policy=data['policy'],baseline=sha(fp),code=sha(__file__),train_only=True,ranked=False,
                  stats=stats,rows=rows,environment_steps=sum(x['n'] for x in rows),
                  warning='Fixed policy, training starts and stochastic actions only. No policy updates. No evaluation samples.'))
    print([(s['span'],s['scale'],s['no_fall'],s['starts']) for s in stats if s['high_risk']])
if __name__=='__main__':
    with lock(ROOT/'ops/locks/correlation'):main()
