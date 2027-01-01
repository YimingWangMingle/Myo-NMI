"""Measure state-dependent knee and ankle responses in unassisted training rollouts."""
from host_gate import require_worker
require_worker()
from tangent_fit import *
from toe_release import features_early
from numpy import pi
LABELS=['support_angle','support_rate','closing','late_support','retard','tibia','trailing','delayed_unload','progression','swing','frontal']
# + entries increase raw excitation, - entries decrease it. All recipes are fitted to the existing MLP.
COUPLING=[{2:.108,3:.143,7:.119,8:-.165,9:-.134},
         {2:.106,3:.185,9:-.123,6:-.042,8:-.141,7:.093},
         {3:.105,8:-.16,9:-.153,2:.112,7:.086,6:-.09},
         {2:.112,3:.157,8:-.14,9:-.17,7:.134,10:.095},
         {2:.15,3:.138,8:-.131,9:-.09,7:.097,11:.046},
         {4:-.16,12:-.18,11:.115,10:.056,5:.03},
         {11:.237,10:.185,4:-.125,12:-.22,5:.075,3:-.074,9:.165},
         {2:-.17,3:-.117,7:-.16,8:.059,9:.18,11:.14,10:.065},
         {7:.18,6:-.07,11:.115,2:-.132},
         {3:.18,4:.098,9:-.11,7:.145,10:.07,8:-.125},
         {0:.067,1:-.059}]
def magnitudes(X,reference=11.,damping=.016):
    flex=-np.degrees(X[:,[9,8]])
    rate=-np.degrees(X[:,[25,24]])
    ankle=np.degrees(X[:,[1,0]])
    hip=np.degrees(X[:,[5,4]])
    dhip=np.degrees(X[:,[21,20]])
    rear=np.clip((3.-hip)/11.,0.,1.)
    load=np.clip(X[:,60:64].reshape(-1,2,2).sum(1)/.38,0.,1.)
    ahead=np.clip((hip-6.)/13.,0.,1.)
    angle=reference-flex
    bend=np.clip(angle/10.,-1.,1.)
    slow=np.clip(-damping*rate/10.,-1.,1.)
    stable=np.clip((23.-flex)/12.,0.,1.)
    # A single unilateral response uses only quantities present in the current real observation.
    opposite=1.-load[:,::-1];outgoing=np.clip((dhip+92.)/85.,0.,1.)
    landing=ahead*stable*np.clip((38.-dhip)/84.,0.,1.)
    near=np.clip((26.-flex)/16.,0.,1.)
    advance=np.clip((hip[:,::-1]-9.)/10.,0.,1.)*rear
    slow_speed=np.clip((.94-X[:,31:32])/.21,-1.,1.)
    drift=X[:,65:66]*2.1+X[:,66:67]*.9
    terms=[load*opposite*stable*bend,load*stable*slow,landing*np.clip(bend+slow,-1.,1.),
              rear*load*near*np.clip(bend+slow,-1.,1.),landing*np.clip(-rate/220.,0.,1.),
              landing*np.clip((ankle+6.)/9.,-1.,1.),advance*np.clip((ankle+3.)/12.,0.,1.),
              load*rear*advance,slow_speed*near*(.39+.61*rear),
              (1.-load)*outgoing*np.clip((55.-flex)/20.,-1.,1.)*(1.-ahead),
              np.clip(drift,-1.,1.)*np.array([1.,-1.])[None,:]*(1.-load)]
    assert np.isfinite(terms).all()
    return np.stack(terms,1)
def geometry(X,x):
    assert X.shape[1]==67
    q=np.array(x['qpos'])
    assert np.allclose(X[:,[9,8]],q[:,[11,28]]) and np.allclose(X[:,[5,4]],q[:,[6,23]])
    assert np.allclose(X[:,[1,0]],q[:,[12,29]])
    e=sim()
    assert list(e.vi[i-16] for i in (25,24,21,20,31))==[11,28,6,23,0]
    assert len(e.si)==4 and e.suit is None and e.bank is bank('train')
def impulses(w,seq,c):
    X=[];prev=[];U=[];T=[]
    for d in seq:
        obs0=d['obs'];p=cycles(d);use=np.isfinite(p).all(1)
        if not use.any():continue
        geometry(obs0,d)
        X.extend(obs0[use]);prev.extend(obs0[:50])
        U.extend(d['action'][use]);T.extend(p[use])
    X=np.asarray(X,dtype=float);prev=np.asarray(prev);U=np.asarray(U);T=np.asarray(T)
    assert len(X)>100
    hidden=features_early(w,X);retain=features_early(w,prev)
    z=(hidden[:,:128]@w[4].T+w[5]).reshape(-1,2,13)
    u=np.tanh(z)
    np.testing.assert_allclose(u.reshape(len(u),26),U,atol=1.e-5,rtol=1.e-5)
    gains=magnitudes(X,c['bend'],c['brake'])
    # Contrast the fitted feedback to the mean command in a phase bin. No future state enters the actor.
    bins=np.floor(T*18.).astype(int)
    avg=np.zeros_like(gains)
    for j in range(18):
        for i in range(2):
            used=bins[:,i]==j
            if used.any():avg[used,:,i]=gains[used,:,i].mean(0)
    total=np.stack((gains,avg),1).reshape(len(X),-1,2)
    effects=[];active=[]
    for j,k in enumerate(total.transpose(1,0,2)):
        target=np.zeros_like(u)
        for m,scale in COUPLING[j%len(COUPLING)].items():
            change=k*scale*2.
            alt=np.arctanh(np.clip(u[:,:,m]+change,-.989,.989))-z[:,:,m]
            val=np.where(change>0,np.maximum(alt,0.),np.minimum(alt,0.))
            target[:,:,m]=np.clip(val,-3.4,3.4)*np.clip(np.abs(change)/.025,0.,1.)
        effects.append(target.reshape(-1,26))
    cov=hidden.T@hidden/len(hidden)+c['guard']*retain.T@retain/len(retain)+np.eye(129)*c['ridge_fit']
    coeff=np.linalg.solve(cov,hidden.T@np.hstack(effects)/len(hidden))
    beta=coeff.T.reshape(len(effects),26,129)
    error=np.sqrt(np.mean((hidden@coeff-np.hstack(effects)).reshape(len(X),len(effects),26)**2,(0,2)))
    projected=np.stack([np.tanh(z.reshape(-1,26)+hidden@b.T)-U for b in beta])
    dist=np.sqrt(np.mean(projected**2,(1,2)))
    for k in (0,1):
        gap=U.reshape(-1,2,13)[:,:,8]
        vals=-np.degrees(X[:,[9,8]])
        ix=(T>=k*.21+.04)&(T<(k+1)*.21+.04)
        active.append(dict(rectus=np.mean(.5+.5*gap[ix]),locked=np.mean(vals[ix]<2.),angle=np.mean(vals[ix])))
    assert len(beta)==2*len(LABELS) and np.isfinite(beta).all()
    return beta,dict(rmse=error,size=dist,active=active,frames=len(X),labels=LABELS),np.vstack([X[::4],prev[::3]])
def apply(w,beta,v):
    assert v.shape==(len(beta),) and len(w)==6 and np.isfinite(v).all()
    p=np.einsum('i,ijk->jk',v,beta)
    return (*w[:4],(w[4]+p[:,:128]).astype('f'),(w[5]+p[:,128]).astype('f'))
def test_path(tag):
    assert require_worker() in ('A','B') and tag in ['cycle-A-00154','cycle-B-00055']
    path=Path('servers',tag[6],'output/candidates',tag,'latest.npz');w=weights(path)
    out=Path('logs','gain-'+tag);out.mkdir(exist_ok=True)
    if (out/'summary.json').exists():return
    c=dict(bend=11.,brake=.032,guard=.23,ridge_fit=.00024)
    ordinary=read('queue/stride.json')['normal']
    build=ordinary[:12];ids=ordinary[22:27];n=426
    assert set(build).isdisjoint(ids)
    with concurrent.futures.ProcessPoolExecutor(5,mp_context=multiprocessing.get_context('fork'),initializer=init_worker) as pool:
        samples=list(pool.map(serialize_sweep,[(i,400,w,True) for i in build]))
        beta,fit,x=impulses(w,[q for r,q in samples if r['ok']],c)
        ns=sum(r['nsub'] for r,q in samples)
        print(tag,fit['active'],np.round(fit['size'],3),flush=True)
        trials=np.vstack([np.zeros(len(beta))]+[a*np.eye(len(beta)) for a in (.41,.88,-.38)])
        compressed(out/'basis.npz',beta=beta,trials=trials)
        rows=[]
        for j in range(0,len(trials),8):
            check()
            req=[(i,n,apply(w,beta,v)) for v in trials[j:j+8] for i in ids]
            buf=list(pool.map(checked_packet,req));ns+=sum(r['nsub'] for r,y in buf)
            for k in range(0,len(buf),len(ids)):
                q=buf[k:k+len(ids)]
                rows.append(dict(all=[r for r,y in q],**profile(q)))
            print(j,sum(t['safe'] for t in rows),flush=True)
    put(out/'summary.json',dict(config=c,source=sha('src/yield_profile.py'),tag=tag,policy=sha(path),split='train',mode='bare',state=fit,
          trials=sha(out/'basis.npz'),build=build,ids=ids,n=n,physical=ns,ppo=False,profiles=rows))
if __name__=='__main__':
    for tag in sys.argv[1:]:test_path(tag)
