"""Infer exact partial-interval lengths for the two terminated train-only elite checks."""
from host_gate import require_worker
require_worker()
from landing import *
from idle import background
def count():
    assert H=='B' and read(Q/'observer.json')['issuer']=='A'
    check();background()
    base=OUT/'R2_landing';s=read(base/'summary.json')
    assert s['split']=='train' and s['condition']=='bare' and s['parent']==sha(T/'latest.npz')
    records=[];total=0;extra=0;prefix=0
    for name in s['accepted']:
        v=read(base/f'{name}.json');r=v['proof']
        for it in range(4):
            with np.load(base/'proposals'/f'{name}-{it}.npz') as z:
                assert len(z['params'])==64 and not z['fall'].any()
                elite=z['params'][np.argsort(z['loss'])[:8]]
        missing=256*36+9*(500-r['prefix'])-v['steps']
        total+=v['steps']*24
        if not missing:continue
        cuts=[];a=0
        for e in elite:
            check()
            res=trial(((r['index'],r['side'],r['train_hit']),e,T/'latest.npz',500,None))
            t=round(res['end']/DT)-24*r['prefix'];extra+=t
            loss=24*res['ticks']-t
            assert 0<=loss<24
            a+=res['ticks'];total-=loss;cuts.append(loss)
        prefix+=24*r['prefix']
        assert a+256*36+500-r['prefix']==v['steps']
        records.append(dict(case=name,shortened_frames=missing,partial_substeps=cuts))
    put(OUT/'R2_counts/summary.json',dict(source=sha(base/'summary.json'),replayed=records,search_physical=total,warmup_included=False,
           audit_physical=extra+prefix))
if __name__=='__main__':count()
