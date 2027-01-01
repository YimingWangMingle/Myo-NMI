"""Preserve verified human actions during fresh PPO using a disjoint auxiliary RNG."""
from moment_study import *
import moment_study as experiment
from tasks import OUT

def plan(source,level):
    assert level in (0,1,2,3)
    return dict(scope='A1-R',mode='bare',split='train',trainable='human',comparison=source,
        level=level,coefficient=[.42,1.8,.88,3.2][level],focus=['moderate','strong','balanced','tight'][level],
        source=sha('src/retention_study.py'),dispatch=sha('src/retention_run.py'))

def link_source(control,dst,doc):
    # Share only immutable training records. The control's search is never charged twice.
    assert doc['spec']['split']=='train' and doc['spec']['mode']=='bare' and doc['spec']['trainable']=='human'
    assert doc['proposal']==sha(control/'initial.npz') and not doc['ppo']
    ids=doc['checked']
    assert ids==doc['spec']['normal'][-10:]+doc['spec']['hard'][4:] and len(set(ids))==18
    assert not set(ids)&set(doc['probe']) and set(ids)<=set(read('queue/stride.json')['legal'])
    files=['initial.npz']+[f'heldout/{i:02}.'+ext for i in ids for ext in ('npz','json')]
    for name in files:
        p=control/name;q=dst/name
        assert p.is_file() and not p.is_symlink()
        q.parent.mkdir(exist_ok=True,parents=True)
        if not q.exists():os.link(p,q)
        assert not q.is_symlink() and p.samefile(q)
    target=dst/'summary.json'
    data=dict(doc,control=control.parent.name,control_sha=sha(control/'summary.json'),physical_steps=0,control_steps=0,cpu_s=0.,wall=0.)
    if not target.exists():put(target,data)
    assert read(target)==data
    return data

def search(folder,path,c):
    cfg=read(folder/'config.json')
    a=cfg['retention']
    assert a==plan(a['comparison'],a['level']) and cfg['aux']==a['coefficient'] and cfg['stride']==c
    assert cfg['mode']=='bare' and cfg['variant']=='gait' and cfg['steps']==253952
    assert cfg['parent']==sha(path.with_suffix('.pt')) and c['parent']==sha(path)
    validate(c)
    if not a['comparison']:return experiment.optimization(folder,path,c)
    name=a['comparison']
    assert name.startswith('cycle-'+H+'-') and len(name)==13 and name[8:].isdigit()
    d=OUT/'candidates'/name
    r=read(OUT/'registry'/(name+'.json'));base=read(d/'config.json')
    assert r['config']==sha(d/'config.json') and base['change'].startswith('moment_') and r['trained']['actual']==253952
    skip={'aux','change','expected','retention','retention_ticket'}
    assert {k:v for k,v in cfg.items() if k not in skip}=={k:v for k,v in base.items() if k not in skip}
    doc=read(d/'search/summary.json')
    assert doc['spec']==c and doc['parent']==sha(path) and doc['proposal']==sha(d/'pre_ppo.npz')
    return link_source(d/'search',folder/'search',doc)

def accept(r):
    return good(r) and not r['fall'] and r['steps']==r['limit']==1110 and r['nsub']==26640 and r['clearance']>=0.

def paired_data(folder,doc,std):
    c=doc['spec'];validate(c)
    ids=doc['checked'];q=folder/'search/initial.npz';w=weights(q)
    assert doc['proposal']==sha(q)==sha(folder/'pre_ppo.npz') and not doc['ppo']
    assert ids==c['normal'][-10:]+c['hard'][4:] and len(set(ids))==18 and not set(ids)&set(doc['probe'])
    records=[];X=[];Y=[];factors=[]
    for i,u in zip(ids,doc['validation'][doc['selected']]['all'],strict=True):
        f=folder/f'search/heldout/{i:02}.npz'
        r=read(f.with_suffix('.json'))
        assert r['i']==i and r['split']=='train' and r['hash']==arr(bank('train')['state'][i]) and sha(f)==r['archive']
        assert all(u[k]==r[k] for k in ('split','i','hash','steps','limit','speed','drift','nsub','repeated','clearance','fall','ok'))
        difficult=i in c['hard']
        records.append(dict(i=i,archive=r['archive'],hash=r['hash'],split='train',used=bool(accept(r)),difficult=difficult))
        if not records[-1]['used']:continue
        with np.load(f) as a:x,y=a['obs'],a['action']
        assert arr(y)==r['trace'] and x.shape==(1110,67) and y.shape==(1110,26)
        assert x.dtype==y.dtype==np.float32 and np.isfinite(x).all() and np.isfinite(y).all()
        np.testing.assert_allclose(run_network(w,x)[2],y,atol=1.5e-5,rtol=0)
        X.append(x);Y.append(y)
        # Emphasize the first two seconds of a recovery. Every accepted trajectory also contributes its full steady period.
        factors.append(np.where(np.arange(len(y))<100,9. if difficult else 3.,1.))
    std=np.asarray(std,dtype=float)
    assert std.shape==(26,) and np.isfinite(std).all() and np.all(std>0)
    scale=13./np.mean(std**2)
    meta=dict(trajectories=records,frames=1110*len(X),reference=doc['proposal'],rollout_samples=0,
       scalar_scale=scale,split='train',scope='A1-R',initial=sha(folder/'search/summary.json'),
       note='Training observations reused after search. Supervised retention only, no teacher actions in the environment.')
    if not X:return None,meta
    importance=np.hstack(factors)
    batch=(np.vstack(X),np.vstack(Y),(importance/importance.mean()*scale).astype(np.float32))
    meta['tensors']=[arr(x) for x in batch]
    return batch,meta

class Streams:
    """Keep PPO permutations unchanged, even on resumption from a rollout boundary."""
    def __init__(self,main,seed,offset):
        self.main=main;self.aux=np.random.default_rng([seed,offset,3581]);self.count=0
    def permutation(self,n):return self.main.permutation(n)
    def integers(self,lo,hi,size):
        self.count+=size
        return self.aux.integers(lo,hi,size=size)

class Retained(prior.DeepLearner):
    def __init__(self,c,init,folder,workers):
        super().__init__(c,init,folder,workers)
        assert not c['recover'] and self.teacher is None
        doc=read(folder/'search/summary.json')
        examples,info=paired_data(folder,doc,self.std)
        path=folder/'retention.json'
        if not path.exists():put(path,info)
        assert read(path)==info
        if examples is not None:self.teacher=tuple(map(self.T.from_numpy,examples))
    def train_batch(self):
        base=self.rng
        stream=Streams(base,self.c['seed'],self.steps)
        self.rng=stream
        try:row=super().train_batch()
        finally:self.rng=base
        assert stream.count==row['actor_steps']*128*(self.teacher is not None)
        row['retention_samples']=stream.count
        if self.teacher is not None:
            x,y,weight=self.teacher
            with self.T.no_grad():row['retention_rms']=float((self.pi(x[::8])-y[::8]).square().mean().sqrt())
        return row

def install_retention():
    prior.optimization=search
    prior.install_deep()
    block.PPO=Retained
