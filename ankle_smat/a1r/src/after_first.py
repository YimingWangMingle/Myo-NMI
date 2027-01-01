"""Post-ablation training-only diagnostic. No development observations are used by search."""
from host_gate import require_worker
require_worker()
from recovery import *
def validate_start_models(tag,arms):
    tasks=[];jobs=[]
    for name in arms:
        p=OUT/'candidates'/name/'latest.npz'
        assert sha(p)==read(p.parent/'trained.json')['model']
        for i in range(96):
            jobs.append((2,i,tag+'/'+name,p,5))
    meter=Meter(tag);rows=defaultdict(list)
    with concurrent.futures.ProcessPoolExecutor(meter.workers,mp_context=multiprocessing.get_context('fork')) as pool:
        fs={pool.submit(replay_train,x):x[2] for x in jobs}
        for f in concurrent.futures.as_completed(fs):
            r=f.result();rows[fs[f]].append(r);meter.units+=r['ticks'];meter.record('trained model startup audit')
    meter.record('audit completed',True)
    summary={}
    for key,a in rows.items():
        a.sort(key=lambda r:r['index'])
        b=[r for r in a if r['legal']];assert len(b)==89
        summary[key]=dict(legal=len(b),fall=[r['index'] for r in b if r['fall']],violation=[r['index'] for r in b if r['first_violation'] is not None],
            illegal=[r['index'] for r in a if not r['legal']],total_steps=sum(r['nsub'] for r in a))
        table(OUT/key/'audit.csv',a)
    put(OUT/tag/'summary.json',summary)
def supplemental():
    while not (LOG/'first-done.json').exists():
        check()
        if 'Traceback' in (LOG/'first.log').read_text():raise RuntimeError('first error')
        time.sleep(4)
    items=read(LOG/'first-done.json')['arms']
    if any(read(OUT/'registry'/('first-'+a+'.json'))['score']['passed'] for a in items):return
    tag='R1_controls' if H=='A' else 'R2_controls'
    validate_start_models(tag,['first-'+a for a in items])
    if H=='A':
        old=read(OUT/'R1_search/summary.json');audit=read(OUT/'R1_audit/summary.json')
        todo=old['unsolved']
        if todo:
            j=dict(hard=todo,invalid=audit['invalid'],matched={str(i):audit['matched'][str(i)] for i in todo})
            search(j,OUT/'R1_extended',1)
        # Retain validated teachers. Add a wider residual basis when a student still fails on training.
        stats=read(OUT/tag/'summary.json')
        remaining=sorted(set(i for a in stats.values() for k in ('fall','violation') for i in a[k]))
        if remaining:
            normal=set(audit['normal'])-set(remaining)
            frac=bank('train')['fraction']
            j=dict(hard=remaining,invalid=audit['invalid'],matched={str(i):min(normal,key=lambda k:abs((frac[i]-frac[k]+.5)%1-.5)) for i in remaining})
            search(j,OUT/'R1_transfer',2)
    put(LOG/'audit-done.json',dict(at=time.time(),role=H,all=items))
if __name__=='__main__':
    with lock(WORK/'supplement.lock'):supplemental()
