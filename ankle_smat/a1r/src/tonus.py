"""Measure how isolated tonic and paired muscle commands change foot contact and knee motion in training."""
from host_gate import require_worker
require_worker()
from anchor_study import *
from toe_release import release_profile
from support_profile import cycle_signals
PAIRS=[
    {8:-1.,7:.48,9:-.30,3:.19},
    {8:-1.,9:.26,7:.39,2:.23},
    {8:-.8,12:-.6,4:-.4,11:-.17},
    {12:-.7,11:-.35,10:-.35,5:-.3},
    {8:-1.,3:-.32,2:-.32,9:-.21,12:-.56,11:-.15,10:-.18},
    {8:-1.3,7:.37,3:-.37,2:.28,9:-.42,6:-.04},
    {8:-1.1,7:.32,9:-.4,12:-.9,4:-.64,11:.25},
    {2:.28,9:-.25,6:-.15,7:.26,10:.28,11:-.23,12:.17},
    {8:-.62,6:-.25,7:.37,2:.24,9:-.31,3:.22,11:.2},
    {5:-.4,10:.2,11:.23,12:-.7,4:-.6},
    {12:-1.,8:-1.3,3:.1,6:-.2,7:.33,9:-.35,10:.12,11:-.43},
    {0:.015,1:-.015,7:.22,8:-.43,3:.2,6:-.23,9:-.29}
]
SCALE=np.array([.066,.073,.34,.47,.75,.55,.36,.35,1.4,.44,.37,.37,1.1])
def pairs():
    base=np.zeros((len(PAIRS),13))
    for i,row in enumerate(PAIRS):
        for j,b in row.items():base[i,j]=b
    return base
def trials():
    a=np.diag(SCALE)
    b=pairs()
    return np.vstack([np.zeros(13),-a,a,-.42*a,.42*a,b,.53*b])
def adjust(w,b):
    assert b.shape==(13,) and np.isfinite(b).all()
    return (*w[:5],(w[5]+np.tile(b,2)).astype('f'))
def response(job):
    i,n,w=job
    r,t=serialize_sweep((i,n,w,True))
    if not r['ok']:return r,None
    a,stats=cycle_signals(t,sim().mg)
    if not len(a):return r,None
    y=np.mean(a,axis=0)
    q=release_profile(t)
    z=np.array([r['err'][3],r['err'][1],r['speed'],abs(r['drift']),r['repeated'],r['err'][4],r['err'][6],
        y[3,0],y[4,5],np.mean(y[1,8:38]),np.mean(y[1,25:42]),np.mean(a[:,7:],axis=(0,2))[:13].mean(),stats[:,1].mean()])
    assert np.isfinite(z).all()
    return dict(r,measures=z,release=q),y
def scan(name):
    assert require_worker() in ('A','B')
    p=Path('servers',name[6],'output/candidates',name,'latest.npz')
    w=weights(p);x=trials();ids=read('queue/stride.json')['normal'][:4]
    with concurrent.futures.ProcessPoolExecutor(5,mp_context=multiprocessing.get_context('fork'),initializer=init_worker) as pool:
        res=list(pool.map(response,[(i,268,adjust(w,b)) for b in x for i in ids]))
    raw=np.array([r.get('measures',np.full(13,np.nan)) for r,y in res]).reshape(len(x),len(ids),13)
    a=Path('logs','tonus-'+name)
    compressed(a.with_suffix('.npz'),delta=x,measures=raw,curves=np.stack([v if v is not None else np.zeros((22,101)) for r,v in res]))
    put(a.with_suffix('.json'),dict(platform=H,scope='A1-R',source=sha('src/tonus.py'),split='train',condition='bare',actor=sha(p),indices=ids,
          archive=sha(a.with_suffix('.npz')),substeps=sum(r['nsub'] for r,v in res),rows=[r for r,v in res]))
    ix=np.flatnonzero(np.isfinite(raw).all((1,2)))
    print(name,'paired',len(ix),'of',len(x),flush=True)
    y=raw[ix].mean(1)
    for k in range(3):
        metric=[y[:,0],y[:,1],y[:,5]][k]
        for j in ([0] if k==0 else [])+list(np.argsort(metric)[:3]):
            print(ix[j],np.round(y[j],3))
if __name__=='__main__':
    for name in sys.argv[1:]:scan(name)
