"""Longer, phase-selective changes in preactivation. Estimate their feasibility in the original human policy."""
from host_gate import require_worker
require_worker()
import hold_probe as probe
from hold_probe import *
from types import SimpleNamespace
from training_buffer import serialize_sweep
LONG=[
 (2,.92,-3,19),(6,.84,-3,19),(10,.6,-3,19),(11,.64,-3,19),(1,1.32,-3,19),
 (5,1.2,-2,20),(0,.94,1,18),(4,1.12,4,21),
 (1,1.27,3,21),(2,.75,2,17),(6,.74,2,17),(11,.60,4,20)]
LABELS=['hold_'+str(i) for i in range(len(LONG))]+['ham','release','lower','swing','trailing','drive','support','roll','front','calf','push','rear','bias','offset','steer','velocity']
def design(p,w,z,obs,leg_bend,shift):
    """Bilateral, shared indices. Each label is a proposed direction, not an accepted recovery demonstration."""
    n=len(z)
    out=[]
    def ramp(a,b,width):
        ticks=(np.mod(p+.3,1.)-.3)*58-shift
        return np.clip(np.minimum(ticks-a+2,b-ticks+2)/width,0.,1.)
    def change(g,muscles):
        val=np.zeros_like(z)
        for m,x in muscles.items():
            u=np.tanh(z[:,:,m]);delta=2.*g*x
            # The diagnostic probes use the same bounded actions. Here the change is projected into network preactivations.
            new=np.arctanh(np.clip(u+delta,-.967,.967))
            correction=np.where(delta>0,np.maximum(0.,new-z[:,:,m]),np.minimum(0.,new-z[:,:,m]))
            val[:,:,m]=np.clip(correction,-4.2,4.2)*np.clip(np.abs(delta)/.05,0.,1.)
        out.append(val)
    for k,amp,a,b in LONG:
        change(ramp(a,b,3.5),{m:v*amp for m,v in GROUPS_HOLD[k].items()})
    gate=ex.pulse
    change(gate(p,.906,.073),{2:.19,3:.14})
    change(gate(p,.555,.073),{12:.2,4:.11,11:-.12,5:-.18})
    change(gate(p,.965,.069),{8:-.26,9:-.35})
    change(gate(p,.688,.12),{7:.23,3:.15,8:-.14,6:-.13})
    change(gate(p,.47,.072),{11:.33,10:.22,12:-.29,5:.12})
    change(gate(p,.374,.088),{2:-.23,7:.25,9:.24,3:-.15})
    change(gate(p,.244,.14),{2:.16,7:.28,3:.2})
    change(gate(p,.997,.107),{12:-.45,11:.27,4:-.16})
    change(gate(p,.055,.09),{6:.2,7:-.16,2:-.08})
    change(gate(p,.367,.13),{11:.2,10:.17,12:-.19})
    change(gate(p,.502,.079),{6:.19,9:.16,2:-.15})
    change(gate(p,.47,.14),{7:-.19,3:.15,8:-.13})
    # Antisymmetric frontal-plane changes, including feedback from the existing bounded offset and velocity observations.
    side=np.array([1.,-1.])[None,:]
    change(np.ones_like(p)*side,{0:.04,1:-.04})
    change(gate(p,.63,.23)*side,{0:.085,1:-.075})
    change(np.clip(4.*obs[:,65:66],-1,1)*side*np.ones_like(p),{0:.10,1:-.11})
    change(np.clip(2.*obs[:,66:67],-1,1)*side*gate(p,.8,.21),{0:.09,1:-.1})
    assert len(out)==len(LABELS)
    return np.stack(out,axis=1).reshape(n,-1)
def fit_long(w,k,seq,guard=.25):
    X=[];ph=[];early=[];theta=[]
    for d in seq:
        p=cycles(d);idx=np.flatnonzero(np.isfinite(p).all(1))
        if not len(idx):continue
        X.extend(d['obs'][idx]);ph.extend(p[idx]);early.extend(d['obs'][:62])
        theta.extend(-np.degrees(np.array(d['qpos'])[idx][:,[11,28]]))
    X=np.array(X);p=np.array(ph);assert len(p)>=100
    theta=np.array(theta)
    np.testing.assert_allclose(theta,-np.degrees(X[:,[9,8]]),rtol=1.e-6,atol=1.e-5)
    phi=features_early(w,X);first=features_early(w,np.array(early))
    z=(phi[:,:128]@w[4].T+w[5]).reshape(-1,2,13)
    delay=[0.,-2.,1.5][k-1]
    labels=design(p,w,z,X,theta,delay)
    reg=phi.T@phi/len(phi)+np.eye(129)*.00022+guard*first.T@first/len(first)
    fit=np.linalg.solve(reg,phi.T@labels/len(phi))
    delta=(phi@fit).reshape(len(phi),len(LABELS),2,13)
    pred=np.tanh(z[:,None,:,:]+delta)-np.tanh(z[:,None,:,:])
    rms=lambda a:np.sqrt(np.mean(a*a,axis=(0,2,3)))
    beta=fit.reshape(129,len(LABELS),26).transpose(1,2,0).copy()
    assert np.isfinite(beta).all()
    return beta,dict(frames=len(X),guard=guard,delay=delay,labels=LABELS,parameters=LONG,excitation_rms=rms(pred)*.5,
             requested_rms=rms(np.tanh(z[:,None]+labels.reshape(delta.shape))-np.tanh(z[:,None]))*.5)
def net(w,beta,z):
    assert len(z)==len(LABELS) and np.isfinite(z).all()
    return ex.project_finite(w,beta,z,ex.GROUPS)
def trial_set():
    v=np.vstack([np.zeros(len(LABELS)),np.eye(len(LABELS))[:len(LONG)]])
    return np.vstack([v,.62*v[1:],1.33*v[1:]])
def bracket(name):
    assert require_worker() in ('A','B')
    p=Path('servers',name[6],'output/candidates',name,'latest.npz');w=weights(p)
    ids=read('queue/stride.json')['normal'];design=trial_set()
    with concurrent.futures.ProcessPoolExecutor(5,mp_context=multiprocessing.get_context('fork'),initializer=init_worker) as pool:
        first=list(pool.map(serialize_sweep,[(i,350,w,True) for i in ids[:11]]))
        beta,stats=fit_long(w,1,[t for r,t in first if r['ok']],guard=.10)
        cases=ids[12:16]
        res=list(pool.map(checked_packet,[(i,245,net(w,beta,z)) for z in design for i in cases]))
    put(f'logs/stance-{name}.json',dict(model=sha(p),split='train',platform=H,code=sha('src/stance_basis.py'),stats=stats,fit=ids[:11],probes=cases,
      directions=design,rows=[r for r,v in res],physical=sum(r['nsub'] for r,v in res+first)))
    print(name,'RMS',np.round(stats['excitation_rms'][:12],3))
    for j,z in enumerate(design):
        rows=[r for r,v in res[j*4:j*4+4] if r['ok'] and r['release']]
        if rows:print(j,len(rows),np.round(np.mean([[*np.array(r['err'])[[1,3]],r['release']['locked'],r['release']['bend'],r['speed'],r['drift']] for r in rows],0),3))
if __name__=='__main__':
    for n in sys.argv[1:]:bracket(n)
