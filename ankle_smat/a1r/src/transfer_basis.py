"""Train-only output directions from loading and unloading pairs, including delays in muscle recruitment."""
from host_gate import require_worker
require_worker()
import excitation as ex
from excitation import *
from load_response import _original_sweep
# Right and left use the same muscle order. Commands remain 26 separate outputs.
CHANNELS=['delayed_calf','delayed_swing','delayed_support','eccentric_brake','push','yield','roll','landing','frontal','extend','drive','release']
def lagged(z,phase,lag):
    # Average phase shifts in the training labels only. At inference there is no phase input.
    N=80;bins=(np.floor(phase*N).astype(int)%N).ravel();x=z.reshape(-1,13)
    counts=np.bincount(bins,minlength=N)
    sums=np.zeros((N,13));np.add.at(sums,bins,x)
    terms=np.exp(-.5*(np.arange(-5,6)/1.7)**2)
    den=sum(g*np.roll(counts,k) for k,g in enumerate(terms,-5))
    a=sum(g*np.roll(sums,k,axis=0) for k,g in enumerate(terms,-5))/np.maximum(den[:,None],1.e-8)
    diff=np.roll(a,lag,axis=0)-a
    return np.clip(diff[bins].reshape(z.shape),-1.8,1.8)
def fit_transfer(w,k,seq):
    X,p,knee,f,z=ex.observations(w,seq)
    assert 1<=k<=3
    phase_lag=lagged(z,p,[3,5,7][k-1])
    transfer=ex.pulse(p,.465,.105)
    strike=ex.pulse(p,.98,.075)
    pre=ex.pulse(p,.887,.085)
    support=ex.pulse(p,.246,.175)
    swing=ex.pulse(p,.66,.105)
    columns=[]
    def schedule(gate,channels):
        x=np.zeros_like(z)
        for c in channels:x[:,:,c]=gate*phase_lag[:,:,c]
        columns.append(x)
    def stimulus(gate,changes):
        x=np.zeros_like(z)
        for c,d in changes.items():x[:,:,c]=ex.logit_change(z[:,:,c],gate*d)
        columns.append(x)
    schedule(transfer,[10,11,12,4,5])
    schedule(np.minimum(1.,transfer+swing),[2,3,6,7,8,9])
    schedule(np.minimum(1.,pre+strike),[2,3,8,9,10,11,12])
    stimulus(pre,{2:.24,3:.12,8:-.21,9:-.12,7:.14})
    stimulus(transfer,{11:.29,10:.24,12:-.21,4:-.14})
    stimulus(strike,{9:-.26,8:-.18,3:.16,2:.08})
    stimulus(support,{12:-.21,4:-.12,11:.11,10:.11})
    stimulus(strike,{12:-.23,4:-.15,11:.16})
    stimulus(strike,{0:.16,1:-.15})
    stimulus(transfer,{9:.31,8:.11,3:-.25,2:-.24})
    stimulus(swing,{7:.16,8:.09,6:-.19,2:-.17,3:.12})
    stimulus(support,{8:-.21,9:-.22,7:.19,6:-.08,2:.16})
    Y=np.stack(columns,axis=1).reshape(len(X),-1)
    R=.00048*np.eye(X.shape[1])*len(X)
    fit=np.linalg.solve(X.T@X+R,X.T@Y)
    beta=fit.reshape(129,len(columns),26).transpose(1,2,0).copy()
    rmse=np.sqrt(np.mean(((X@fit-Y).reshape(len(X),len(columns),26))**2,axis=(0,2)))
    assert np.isfinite(beta).all() and len(columns)==len(CHANNELS)
    return beta,dict(method='transfer',samples=len(p),rmse=rmse,channels=CHANNELS,lag_percent=[3.75,6.25,8.75][k-1],
        force0=float(np.mean(f[p<.05])),force50=float(np.mean(f[(p>=.48)&(p<.54)])),knee20=float(np.mean(knee[(p>.12)&(p<.28)])))
def actor(w,beta,x):
    assert x.shape==(len(CHANNELS),) and np.isfinite(x).all()
    return ex.project_finite(w,beta,x,ex.GROUPS)
def norm_state(x):
    return np.sqrt(np.mean(x*x))
def local_check(name):
    assert require_worker() in ('A','B')
    path=Path('servers',name[6],'output/candidates',name,'latest.npz')
    spec=read('servers/A/queue/stride.json')
    w=weights(path);fit=spec['normal'][:6];hold=spec['normal'][6:9]
    with concurrent.futures.ProcessPoolExecutor(4,mp_context=multiprocessing.get_context('fork'),initializer=init_worker) as pool:
        first=list(pool.map(_original_sweep,[(i,350,w,True) for i in fit]))
        beta,n=fit_transfer(w,2,[d for r,d in first if r['ok']])
        z=.65*np.eye(len(CHANNELS));zz=np.vstack([np.zeros(len(z)),z,-z])
        d=list(pool.map(wf.packet,[(i,250,actor(w,beta,x)) for x in zz for i in hold]))
    res=[];cost0=[]
    for k,x in enumerate(zz):
        sub=d[k*len(hold):(k+1)*len(hold)]
        items=np.array([r['err'] for r,y in sub if r['ok']])
        y=np.median(items,0) if len(items) else None
        res.append(dict(coeff=x,rows=[r for r,y in sub],median=y))
        if len(items):cost0.append((y[3]+.018*y[1],k,np.round(y[[1,3,4,6]],4),len(items)))
    print(name,len(hold),cost0[:1],sorted(cost0)[:5])
    put(Path('logs',name+'-transfer-sweep.json'),dict(provenance=require_worker()+' training diagnostics',model=sha(path),source=sha('src/transfer_basis.py'),split='train',
        fit=fit,hold=hold,substeps=sum(r['nsub'] for r,y in first+d),training=False,stats=n,directions=res))
if __name__=='__main__':
    for model in sys.argv[1:]:local_check(model)
