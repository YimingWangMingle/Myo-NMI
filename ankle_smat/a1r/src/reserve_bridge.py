"""Resume the ankle study without re-collecting completed populations. Isolate multiprocessing targets."""
from host_gate import require_worker
require_worker()
import multiprocessing
import balance_run as worker
from balance_run import *
from types import SimpleNamespace
from concurrent.futures import ProcessPoolExecutor
from multiprocessing.reduction import ForkingPickler
def stable_sweep(job):
    return lr._original_sweep(job)
class ResumePool(ProcessPoolExecutor):
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        self.epoch=0;self.folder=OUT/'candidates'/read(ROOT/'state.json')['candidate']/'search'
    def map(self,fn,items,**kwargs):
        if fn is rs.early:
            i=self.epoch;self.epoch+=1
            seq=self.folder/f'training-{i:02}.json';pack=self.folder/f'proposals-{i:02}.npz'
            if seq.exists() and pack.exists():
                c=read(self.folder.parent/'config.json');x=c['stride']
                parent=read(OUT/'decisions'/(self.folder.parent.name+'.json'))['parent']
                p=OUT/'candidates'/parent/'latest.npz';assert x['parent']==sha(p)
                w=weights(p);r=read(seq)
                with np.load(pack) as z:params=z['params']
                with np.load(self.folder/'projection.npz') as z:beta=z['beta']
                assert len(items)==len(r)==len(params)*16
                for idx,(job,t) in enumerate(zip(items,r,strict=True)):
                    assert job[0]==t['i'] and job[2]==t['limit'] and t['split']=='train'
                    if idx%16==0:
                        for a,b in zip(job[1],rs.shift(w,beta,params[idx//16]),strict=True):np.testing.assert_array_equal(a,b)
                put(self.folder/f'recovered-{i:02}.json',dict(source=sha(seq),proposal=sha(pack),retained=sum(g['nsub'] for g in r),added=0))
                return iter(r)
        return super().map(fn,items,**kwargs)
def current():return dict(**combined(),bridge=sha('src/reserve_bridge.py'))
def setup():
    worker.enable()
    rs.sweep=stable_sweep
    rs.concurrent=SimpleNamespace(futures=SimpleNamespace(ProcessPoolExecutor=ResumePool))
    ppo.signature=current;block.signature=current
    for fn in (rs.sweep,rs.early,opt.sweep,ppo.rollout):ForkingPickler.dumps(fn)
def issue():
    admitted()
    put(Q/'recover-reserve.json',dict(source=sha('src/reserve_bridge.py'),grant=sha(Q/'reserve.json'),issuer='A',mode='bare',trainable=['human'],at=time.time()))
def run_bridge():
    q=read(Q/'recover-reserve.json')
    assert q['source']==sha('src/reserve_bridge.py') and q['grant']==sha(Q/'reserve.json') and q['issuer']==H=='A' and q['trainable']==['human'] and q['mode']=='bare'
    worker.s.install=setup
    # Worker.begin installs its named entry point after owning both locks.
    worker.enable=install_entry
    worker.begin()
_orig=worker.enable
def install_entry():
    worker.enable=_orig
    setup()
def test():
    setup()
    with ProcessPoolExecutor(2,mp_context=multiprocessing.get_context('fork')) as p:
        a,b=list(p.map(rs.sweep,[(0,160,weights(T/'latest.npz'),False)]*2))
        assert a['speed']==b['speed'] and a['nsub']==b['nsub']==3840
        assert p.submit(opt.sweep,(0,250,weights(T/'latest.npz'),False)).result()['ok']
    print('verified independent process targets')
if __name__=='__main__':
    if sys.argv[1:]==['issue']:issue()
    elif sys.argv[1:]==['test']:test()
    elif not sys.argv[1:]:run_bridge()
    else:raise SystemExit(2)
