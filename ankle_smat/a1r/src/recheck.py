from host_gate import require_worker
require_worker()
from tasks import *
from judge import trajectory
def one(q):
    r=read(q)
    trajectory(r,q.with_suffix('.npz'),T/'latest.npz')
    assert read('inputs/controls.json')[f"{r['cid']}-{r['index']}"]['host']==H and not r['disagreement']
    return [r['cid'],r['index'],r['archive']]
if __name__=='__main__':
    check()
    p=list((OUT/'R0_baseline').glob('*.json'))
    with concurrent.futures.ProcessPoolExecutor(capacity()['workers']) as ex:verified=list(ex.map(one,p))
    assert len(verified)==read(LOG/'r0.json')['n']
    put(LOG/'r0-recheck.json',dict(host=H,n=len(p),time=time.time(),verified=verified))
