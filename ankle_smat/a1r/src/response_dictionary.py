"""Identify closed-loop human responses to short, signed muscle pulses in ordinary training starts."""
from host_gate import require_worker
require_worker()
import strike_probe as probe
from strike_probe import *
from functools import partial
def targets():
    h=desired()['curves'].mean(0)
    period=np.mean(120*HZ/desired()['scalars'][:,0])
    def at(j,a,b):
        return np.interp(np.arange(a,b)*100/period,np.arange(101),h[j]).mean()
    # Only the training loss uses these local targets. The original full-precision evaluator is independent.
    return np.array([0.,-.21,h[1,0],at(1,4,12),at(1,12,20),at(3,0,4),np.interp(50+np.arange(4)*100/period,np.arange(101),h[3]).mean(),
                  .9,0.,0.,1.05])
def solve_moves(y,motion=.3):
    # y[:,0] is the unmodified policy. Each column pair changes the same muscle and timing.
    # The two signs are estimated separately because muscle excitations clip at zero and one.
    assert y.shape[1:]==(2*len(PROBES)+1,len(KEYS)) and np.isfinite(y[:,0]).all()
    norm=np.array([2.,.25,6.,8.,9.,.35,.35,.5,.052,.35,.65])
    base=y[:,0]
    aim=targets()
    residual=(aim-base)/norm
    residual[:,[0,7,8,9]]=0.
    residual[:,1]=np.maximum(0.,residual[:,1])
    residual[:,10]=np.minimum(0.,residual[:,10])
    response=(y[:,1:]-base[:,None,:])/norm
    valid=np.isfinite(response).all(2)
    good=valid.mean(0)>=.8
    a=np.clip(np.where(valid[:,:,None],response,0.),-2.25,2.25)
    a[:,~good,:]=0.
    assert np.isfinite(a).all()
    A=a.mean(0)
    active=[1,2,3,4,5,6,10]
    goals=np.zeros((len(active)+3,len(KEYS)))
    # Three groups aim at simultaneous loading, unloading and entering stance with a flexed knee.
    goals[:3,active]=[[1.,1.,1.,1.,1.,1.,.68],[.2,1.,1.,1.,.19,.19,.16],[1.,.3,.3,.14,1.,1.,.75]]
    for j,v in enumerate(active):goals[j+3,v]=1.
    b=goals*residual.mean(0)
    # Penalize case-to-case variability and strong impulse contributions.
    G=A@A.T+motion*np.einsum('snk,smk->nm',a-A,a-A)/len(a)
    G+=np.eye(len(G))*.44
    rate=.94/np.linalg.eigvalsh(G)[-1]
    right=b@A.T
    z=np.zeros_like(right)
    for _ in range(170):
        z=np.clip(z+rate*(right-z@G-.004),0.,1.14)
    # If a measured directional effect is present in both signs, keep the larger one.
    n=len(PROBES)
    x=z[:,:n]-z[:,n:]
    predicted=np.concatenate([np.maximum(x,0),np.maximum(-x,0)],axis=1)@A
    return x*.34,dict(average=base.mean(0),nominal=aim,n_used=len(base),censored=int((~valid).sum()),suppressed=int((~good).sum()),
                       implied=predicted*norm,labels=KEYS,norm=np.linalg.norm(x,axis=1),regularizer=motion)
def fit_moves(w,seq,x,anchor):
    labels=[];obs0=[];early=[]
    for t in seq:
        p=cycles(t)
        events0=events(t['force'])[1]
        target=np.zeros((len(p),len(x),2,13))
        for side in (0,1):
            for tt in np.flatnonzero(events0[:,side]):
                if tt<OFFSET or tt-OFFSET+DURATION>len(p):continue
                target[tt-OFFSET:tt-OFFSET+DURATION]+=np.stack([perturb(side,z).reshape(DURATION,2,13) for z in x],axis=1)
        ix=np.flatnonzero(np.isfinite(p).all(1)&(np.arange(len(p))>=OFFSET)&(np.arange(len(p))<len(p)-DURATION+OFFSET))
        if len(ix):
            obs0.extend(t['obs'][ix]);labels.extend(target[ix])
            early.extend(t['obs'][:63])
    X=features_early(w,np.array(obs0));first=features_early(w,np.array(early))
    z=(X[:,:128]@w[4].T+w[5])[:,None,:]
    expected=np.array(labels).reshape(len(X),len(x),26)
    Y=ex.logit_change(z,expected).reshape(len(X),-1)
    C=X.T@X/len(X)+.00056*np.eye(129)+anchor*first.T@first/len(first)
    beta=np.linalg.solve(C,X.T@Y/len(X))
    response=np.tanh(z+(X@beta).reshape(len(X),len(x),26))-np.tanh(z)
    rms=lambda a:np.sqrt(np.mean(a**2,axis=(0,2)))
    return beta.reshape(129,len(x),26).transpose(1,2,0).copy(),dict(frames=len(X),request=rms(expected),fitted=rms(response),rmse=rms(response-expected),anchor=anchor)
PULSE_NAMES=['coordinated','bend','loading','braking','angle','early_stance','mid_stance','advancing','trailing','peak']
LONG_NAMES=['hamstrings','hind_soleus','roll','dorsi','hip_support','thigh','hip_load','sustain','flex','moment','toe_off','late']
NAMES=PULSE_NAMES+LONG_NAMES
def sustained():
    # Extend the single time-window study to overlapping pulses, including the opposite leg.
    x=np.zeros((len(LONG_NAMES),len(PROBES)))
    def add(j,positions,contra,muscles):
        for p in positions:
            for muscle,value in muscles.items():x[j,PROBES.index((p,contra,muscle))]=value
    add(0,[-9,-5],0,{2:.26,3:.08})
    add(1,[-5,-1],1,{11:.32,10:.22})
    add(2,[-5,-1],0,{11:.29,10:.13,12:-.19})
    add(3,[-9,-5,-1,4],0,{12:-.4,4:-.16})
    add(4,[-5,-1,4],1,{6:.24,7:-.1})
    add(5,[-5,-1,4],0,{8:-.30,7:.24,2:.14})
    add(6,[-1,4,10],0,{2:.27,6:-.26,7:.28})
    add(7,[-1,4,10,16],0,{3:.21,8:-.24,9:-.36,7:.12})
    add(8,[4,10,16],0,{10:.28,11:-.22,3:.17,2:.13})
    add(9,[-5,-1,4,10,16],0,{2:.15,3:.22,7:.15,9:-.27,10:.16,11:-.13})
    add(10,[-9,-5,-1],1,{9:.17,2:-.14,12:-.16,11:.16})
    add(11,[4,10,16],1,{7:.20,3:.17,8:-.1,12:.15})
    return x
def basis(w,k,seq,*,pulse,guard):
    x,metrics=solve_moves(pulse,[.18,.5,.08][k-1])
    z=np.vstack([x,sustained()])
    beta,rep=fit_moves(w,seq,z,guard)
    assert beta.shape==(len(NAMES),26,129) and np.isfinite(beta).all()
    return beta,dict(diagnostics=metrics,fit=rep,probes=PROBES,directions=z)
def apply(w,beta,z):
    assert len(z)==len(NAMES) and np.isfinite(z).all()
    return ex.project_finite(w,beta,z,ex.GROUPS)
def measure_family(path,ids,n,directory,workers):
    """Keep the incomplete trials too. They are censored in the sensitivity fit, never counted as successes."""
    b=directory/'impulses.npz';report=directory/'impulses.json'
    controls=read('queue/stride.json')['normal']
    assert ids and len(set(ids))==len(ids) and set(ids)<=set(controls) and n>=4
    design=np.eye(len(PROBES))*.34;u=np.vstack([np.zeros(len(PROBES)),design,-design])
    if report.exists():
        r=read(report)
        assert r['policy']==sha(path) and r['archive']==sha(b) and r['ids']==ids and r['n']==n and r['split']=='train'
        with np.load(b) as d:
            np.testing.assert_array_equal(d['probe'],u)
            return d['result']
    begin=time.time()
    usage=measure()[0] if H in ('A','B') else 0.
    w=weights(path)
    with concurrent.futures.ProcessPoolExecutor(workers,mp_context=multiprocessing.get_context('fork'),initializer=init_worker) as pool:
        source=list(pool.map(stride_from,[(i,num%2,w) for num,i in enumerate(ids)]))
        valid=[q for q in source if q['found']][:n]
        if len(valid)<3:raise ArithmeticError('lack of training contacts for paired perturbations')
        check()
        sims=list(pool.map(test_one,[(q,w,perturb(q['leg'],z)) for q in valid for z in u],chunksize=3))
    y=np.array([v if v is not None else np.full(len(KEYS),np.nan) for m,v in sims]).reshape(len(valid),len(u),len(KEYS))
    good=np.isfinite(y[:,0]).all(1)
    assert good.sum()>=2
    s=y[good]
    compressed(b,probe=u,result=s,all_results=y,mask=good)
    put(report,dict(split='train',source=sha('src/strike_probe.py'),dictionary=sha('src/response_dictionary.py'),policy=sha(path),n=n,ids=ids,labels=KEYS,
        archive=sha(b),probes=PROBES,physical_steps=sum(m for m,v in sims)+sum(q['steps'] for q in source),trials=len(sims),
        cpu_s=measure()[0]-usage if H in ('A','B') else None,platform=H,wall=time.time()-begin,unusable=int(np.isnan(y[:,:,0]).sum()),
        cases=[{k:d for k,d in q.items() if k not in ['fragment','replay']} for q in source],used=[q['i'] for q,k in zip(valid,good) if k]))
    return s
def bracket(name):
    assert require_worker() in ('A','B')
    path=Path('servers',name[6],'output/candidates',name,'latest.npz');w=weights(path)
    y=np.load('logs/strike-'+name+'.npz')['result']
    ids=read('queue/stride.json')['normal']
    design=np.vstack([np.zeros(len(NAMES)),np.eye(len(NAMES)),2.1*np.eye(len(NAMES))[:3]])
    with concurrent.futures.ProcessPoolExecutor(5,mp_context=multiprocessing.get_context('fork'),initializer=init_worker) as pool:
        train=list(pool.map(serialize_sweep,[(i,350,w,True) for i in ids[:9]]))
        beta,stats=basis(w,1,[t for r,t in train if r['ok']],pulse=y,guard=.55)
        ids0=ids[10:14]
        data=list(pool.map(checked_packet,[(i,289,apply(w,beta,z)) for z in design for i in ids0]))
    put('logs/measured-'+name+'.json',dict(platform=H,role='ordinary training probes',train=ids[:9],held=ids0,policy=sha(path),basis=stats,design=design,
            data=[r for r,v in data],physical_steps=sum(r['nsub'] for r,v in train+data),source=sha('src/response_dictionary.py')))
    print(name,'fitted actions',np.round(stats['fit']['fitted'],3))
    for i,z in enumerate(design):
        group=[r for r,v in data[i*4:i*4+4] if r['ok'] and r['release']]
        if group:print(i,len(group),np.round(np.mean([[*np.array(r['err'])[[1,3,4]],r['release']['locked'],r['release']['bend']] for r in group],0),3))
if __name__=='__main__':
    for name in sys.argv[1:]:bracket(name)
