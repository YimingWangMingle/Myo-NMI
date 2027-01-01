"""Additional 30-second train-only contact regression when the ten-second queue is empty."""
from host_gate import require_worker
require_worker()
from observer import *
import observer as monitor_api
from local import running
from handover_audit import pending
base_queue=monitor_api.backlog
base_audit=monitor_api.audit
def longer(v):
    q=base_queue(v)
    if q:return q
    short=OUT/'train_checks';extra=OUT/'train_long';extra.mkdir(exist_ok=True)
    leaders=read(OUT/'leaders.json')
    rows=[read(t) for t in (OUT/'registry').glob('*.json')]
    lookup={r['candidate']:r for r in rows if r['cid']==2}
    order=[leaders['balanced'],leaders['safest'],leaders['humanlike']]+leaders['front']+[r['candidate'] for r in sorted(lookup.values(),key=lambda k:k['time'],reverse=True)]
    for name in dict.fromkeys(order):
        if name not in lookup:continue
        r=lookup[name];digest=r['sha'];folder=extra/digest
        if (folder/'summary.json').exists() or not (short/digest/'summary.json').exists():continue
        if r['score']['strict']<16 and name not in leaders['front']:continue
        report=read(short/digest/'summary.json')
        assert report['policy']==digest and report['split']=='train'
        folder.mkdir(exist_ok=True)
        ids=[i for i in v['hard']+v['normal'] if i not in report['failed']]
        todo=[i for i in ids if not (folder/f'{i:02}.json').exists()]
        if todo:return collections.deque((folder,digest,i,OUT/'candidates'/name/'latest.npz',1500) for i in todo)
        data=[read(folder/f'{i:02}.json') for i in ids]
        assert all(a['split']=='train' and a['policy']==digest and a['limit']==1500 for a in data)
        put(folder/'summary.json',dict(policy=digest,split='train',physical=sum(a['nsub'] for a in data),eligible=len(data),
           passed_motion=sum(a['ok'] for a in data),repeat=sum(a['repeated']>0 for a in data),lateral=sum(abs(a['drift'])>1. for a in data),name=name,
           short=sha(short/digest/'summary.json'),seconds=30))
    return collections.deque()
def do_audit(job):
    if len(job)==4:return base_audit(job)
    assert os.sched_getscheduler(0)==os.SCHED_IDLE
    check()
    folder,digest,i,path,n=job
    assert n==1500 and folder.parent==OUT/'train_long' and sha(path)==digest and i in read(Q/'first.json')['legal']
    row=sweep((i,n,weights(path),False))
    assert row['hash']==arr(bank('train')['state'][i]) and row['split']=='train'
    put(folder/f'{i:02}.json',dict(**row,policy=digest,training=False,objective='longer contact and balance regression'))
    return row['nsub']
def configure_extra():
    from multiprocessing.reduction import ForkingPickler
    monitor_api.backlog=longer;monitor_api.audit=do_audit
    ForkingPickler.dumps(do_audit)
def perform():
    from contact_run import permission
    permission()
    configure_extra()
    with lock(WORK/'observer.lock'):monitor_api.monitor()
if __name__=='__main__':perform()
