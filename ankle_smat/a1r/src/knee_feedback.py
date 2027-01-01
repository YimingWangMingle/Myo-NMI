"""Examine recruitment during the part of support in which the knee stays close to extension."""
from host_gate import require_worker
require_worker()
from yield_profile import *
from toe_release import release_profile
from gait import features
from adapt import init_lane
from types import SimpleNamespace
def dimensions(i):
    obj=SimpleNamespace(e=sim());restore(obj.e,i);init_lane(obj)
    assert obj.e.suit is None and obj.e.bank is bank('train')
    return obj.leg,obj.e.mg/9.81
def loading(d):
    p=cycles(d)
    mask=(p>=.25)&(p<.46)
    if not mask.any() or not np.all(mask.sum(0)):return None
    act=d['action'].reshape(-1,2,13)*.5+.5
    knee=-np.degrees(np.array(d['qpos'])[:,[11,28]])
    gain=np.clip((9.-knee)/10.,0.,1.)
    def worse(z):return float(np.max(np.sum(z*mask,0)/mask.sum(0)))
    def lower(z):return -worse(-z)
    return dict(locked=worse(knee<2.),bend=lower(knee),rectus=worse(act[:,:,8]),vasti=worse(act[:,:,9]),compensation=worse((act[:,:,8]+act[:,:,9])*.5*gain),
       action_sq=float(np.mean(act**2)),count=mask.sum(0))
def measured(job):
    i,n,w=job
    leg,kg=dimensions(i)
    r,d=serialize_sweep((i,n,w,True))
    assert r['split']=='train' and arr(bank('train')['state'][i])==r['hash']
    if not r['ok']:return r,None
    x=loading(d)
    if x is None:return dict(r,ok=False,detail='support unavailable'),None
    q=np.array(d['qpos'])[:,[6,11,12,23,28,29]].reshape(-1,2,3)
    g=features(np.degrees(q)*[1.,-1.,1.],d['force'],np.asarray(d['heel']),leg,kg,(2. if n>=500 else 1.,sim().d.time))
    ref=desired()
    dc=(g['curves']-ref['curves'])/np.array(P['tol'][:4])[None,:,None]
    ds=(g['scalars']-ref['scalars'])/np.array(P['tol'][4:])
    np.testing.assert_allclose(np.c_[np.sqrt(np.mean(dc*dc,-1)),abs(ds)],np.asarray(r['side'])/P['tol'],rtol=2e-9,atol=1.e-10)
    r.update(release=release_profile(d),load=x)
    return r,np.r_[dc.ravel(),ds.ravel(),(r['speed']-.9)/.09,r['drift']/.42]
def extension(w,seq,c):
    base,detail,obs0=impulses(w,seq,c)
    # Separate knee extension, biarticular hip effects and calf activity on the late supporting leg.
    X=[];early=[];P0=[]
    for d in seq:
        p=cycles(d)
        idx=np.isfinite(p).all(1)
        if idx.sum()<24:continue
        X.extend(d['obs'][idx]);early.extend(d['obs'][:50]);P0.extend(p[idx])
    X=np.asarray(X,dtype=float);p=np.array(P0)
    hidden=features_early(w,X);keep=features_early(w,np.asarray(early))
    b=c['bend']
    k=-np.degrees(X[:,[9,8]]);v=-np.degrees(X[:,[25,24]])
    hip=np.degrees(X[:,[5,4]])
    load=np.clip(X[:,60:64].reshape(-1,2,2).sum(1)/.35,0.,1.)
    early=np.clip((hip+4.)/14.,0.,1.)
    lag=np.clip((6.-hip)/11.,0.,1.)
    stable=load*np.clip((b-k-c['brake']*v)/10.,-.6,1.)*np.clip((25.-k)/11.,0.,1.)
    level=np.clip((.885-X[:,31:32])/.18,-1.,1.)
    passive=(k<22.)*np.clip((40.-v)/105.,0.,1.)*early
    push=lag*np.clip((hip[:,::-1]-8.)/12.,0.,1.)
    data=[(stable,{8:-2.1}),(stable,{9:-.96}),(stable,{7:1.2,6:-.63}),(stable,{3:1.22,2:.64}),
         (lag*stable,{10:1.53,11:-.82,12:.94}),(stable*early,{8:-1.95,9:-1.04,3:.53}),
         (level*lag*load,{11:.91,10:.57,12:-1.57,5:.49}),(level*early,{6:.63,7:-.81,2:.46}),
         (level*(1.-load),{7:1.,3:.55,8:-1.6,9:-.64}),(passive,{8:-1.73,12:-1.33,2:.6,3:.7}),
         (push,{7:-.91,3:-.76,8:1.2,9:1.08}),(push,{11:1.22,10:.89,12:-1.96,4:-1.64})]
    d=np.zeros((len(X),len(data),2,13))
    for j,(signal,strength) in enumerate(data):
        for m,s in strength.items():d[:,j,:,m]=s*signal
    cov=hidden.T@hidden/len(hidden)+c['guard']*keep.T@keep/len(keep)+np.eye(129)*c['ridge_fit']
    b=np.linalg.solve(cov,hidden.T@d.reshape(len(X),-1)/len(X)).T.reshape(-1,26,129)
    assert np.isfinite(b).all()
    return np.concatenate([base,b]),dict(detail,extra=len(b)),obs0
def tests(n):
    base=np.zeros((9,n))
    base[1,22]=1.
    base[2,[22,23]]=[1.,1.]
    base[3,[22,23,24]]=[1.,.75,.82]
    base[4,[22,23,24,25]]=[1.,.72,.9,.7]
    base[5,[22,23,24,25,26,32,33]]=[1.,.64,.78,.58,.48,.32,.43]
    base[6,[0,1,3,7,8]]=[.7,.57,.81,.72,.33]
    base[7,[27,28,29,30,31]]=[.88,.9,.68,.6,.71]
    base[8,[22,24,27,28,30,32,33]]=[.67,.65,.56,.64,.71,.52,.47]
    return np.vstack([base[:1]]+[a*base[1:] for a in [.33,.66,.91,1.23,1.64]])
def mechanism(tag):
    assert require_worker() in ('A','B') and tag in ['cycle-A-00154','cycle-B-00055']
    path=Path('servers',tag[6],'output/candidates',tag,'latest.npz');w=weights(path)
    out=Path('logs','muscle-'+tag);out.mkdir(exist_ok=True)
    if (out/'summary.json').exists():return
    c=dict(bend=11.,brake=.032,guard=.23,ridge_fit=.00024)
    ordinary=read('queue/stride.json')['normal'];build=ordinary[:12];ids=ordinary[12:20];n=416
    assert set(build).isdisjoint(ids)
    with concurrent.futures.ProcessPoolExecutor(5,mp_context=multiprocessing.get_context('fork'),initializer=init_worker) as pool:
        samples=list(pool.map(serialize_sweep,[(i,400,w,True) for i in build]))
        beta,fit,x=extension(w,[q for r,q in samples if r['ok']],c)
        ns=sum(r['nsub'] for r,q in samples)
        trials=tests(len(beta))
        compressed(out/'basis.npz',beta=beta,trials=trials)
        rows=[]
        for j in range(0,len(trials),4):
            check()
            req=[(i,n,apply(w,beta,v)) for v in trials[j:j+4] for i in ids]
            buf=list(pool.map(measured,req));ns+=sum(r['nsub'] for r,y in buf)
            for k in range(0,len(buf),len(ids)):
                q=buf[k:k+len(ids)];u=[r['load'] for r,y in q if r['ok']]
                load={g:np.mean([v[g] for v in u]) for g in ['locked','bend','rectus','vasti','compensation']} if u else None
                rows.append(dict(all=[r for r,y in q],**profile(q),load=load))
            print(j,[(r['safe'],r['valid'],None if not r['load'] else round(float(r['load']['bend']),2)) for r in rows[-4:]],flush=True)
    put(out/'summary.json',dict(config=c,source=sha('src/knee_feedback.py'),definition=sha('src/yield_profile.py'),tag=tag,policy=sha(path),split='train',mode='bare',
           state=fit,trials=sha(out/'basis.npz'),build=build,ids=ids,n=n,physical=ns,ppo=False,profiles=rows))
if __name__=='__main__':
    for tag in sys.argv[1:]:mechanism(tag)
