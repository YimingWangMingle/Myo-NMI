"""Compare transient vs sustained groups of muscle excitations on paired, unmodified training trajectories."""
from host_gate import require_worker
require_worker()
from strike_probe import *
from training_buffer import align
GROUPS_HOLD=[
    {2:.52},
    {3:.62,9:-.59},
    {2:.42,6:-.48,7:.62},
    {2:.32,3:.27,7:.6,8:-.53,9:-.63},
    {3:.45,8:-.72,9:-.63,7:.36},
    {10:.54,11:-.48,12:.18},
    {2:.3,3:.37,7:.55,6:-.32,8:-.52,9:-.48,10:.24,11:-.2},
    {11:.54,12:-.52,4:-.23,10:.32},
    {11:-.5,12:.57,4:.2,5:-.18},
    {7:.63,6:-.33,8:-.32},
    {2:.40,3:.19,6:-.36,7:.64,8:-.56,9:-.76,10:.51,11:-.43,12:.22},
    {2:.20,3:.58,6:-.19,7:.54,8:-.24,9:-.38,10:.57,11:-.51,12:.23},
]
def variants():
    return [(0.,0,0,0)]+[(delta,k,b,e) for k in range(len(GROUPS_HOLD)) for b,e in [(-7,9),(-3,19),(2,18),(6,22)] for delta in [.6,1.,1.55]]
def holding(side,spec):
    amp,k,start,end=spec
    u=np.zeros((DURATION,2,13))
    t=np.arange(DURATION)-OFFSET
    gate=np.minimum(1.,np.maximum(0.,np.minimum(t-start+2,end-t+2)/3))
    for i,a in GROUPS_HOLD[k].items():u[:,side,i]=2.*amp*a*gate
    return u.reshape(len(t),26)
def diagnose_hold(name):
    assert require_worker() in ('A','B')
    v=read('queue/stride.json');p=Path('servers',name[6],'output/candidates',name,'latest.npz');w=weights(p)
    specs=variants()
    with concurrent.futures.ProcessPoolExecutor(5,mp_context=multiprocessing.get_context('fork'),initializer=init_worker) as pool:
        source=list(pool.map(stride_from,[(i,j%2,w) for j,i in enumerate(v['normal'][:8])]))
        states=[d for d in source if d['found']][:6]
        data=list(pool.map(test_one,[(d,w,holding(d['leg'],spec)) for d in states for spec in specs],chunksize=3))
    y=np.array([r if r is not None else np.full(11,np.nan) for steps,r in data]).reshape(len(states),len(specs),11)
    ok=np.isfinite(y).all(2)
    base=y[:,0]
    assert ok[:,0].all()
    f=Path('logs','hold-'+name)
    compressed(f.with_suffix('.npz'),trial=y,valid=ok,specs=np.array(specs))
    put(f.with_suffix('.json'),dict(source=sha('src/hold_probe.py'),model=sha(p),original=sha('src/strike_probe.py'),split='train',mode='bare',
        archive=sha(f.with_suffix('.npz')),physical_steps=sum(steps for steps,r in data)+sum(d['steps'] for d in source),labels=KEYS,
        cases=[{k:t for k,t in d.items() if k not in ['fragment','replay']} for d in source],used=[d['i'] for d in states]))
    # Never treat these single-window fragments as successful teachers.
    complete=np.flatnonzero(ok.all(0))
    z=y[:,complete].mean(0)
    print(name,'valid',len(complete),'of',len(specs),'peak mean bend',z[:,4].max())
    err=np.array([0.,0.,5.4,13.8,11.6,.48,.78,0.,0.,0.,1.])
    loss=np.mean((((y[:,complete]-err)/np.array([5,200.,6,7.,8.,.45,.45,99.,99.,99.,.8]))**2).sum(-1),0)
    speed=np.abs(y[:,complete,7:10]-base[:,None,7:10])/np.array([.3,.05,.2])
    rank=np.argsort(loss+np.mean(np.square(speed),axis=(0,2)))
    for j in np.r_[0,rank[:6]]:print(specs[complete[j]],np.round(z[j],2))
if __name__=='__main__':
    for n in sys.argv[1:]:diagnose_hold(n)
