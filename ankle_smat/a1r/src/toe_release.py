"""Estimate toe-off stability in training trajectories without modifying the original contact detector."""
from host_gate import require_worker
require_worker()
import transfer_fit as lineage
from transfer_fit import *
from load_response import _original_sweep
from contact_events import minimum,locations
from functools import lru_cache
@lru_cache(None)
def dry_geom():
    # A separate data object for kinematics. It cannot affect the simulated rollout.
    m=sim().m;d=mj.MjData(m)
    ids=[m.geom('toes_'+j+'_geom_1').id for j in 'rl']
    return m,d,ids,[locations(m,g) for g in ids]
def release_profile(trace):
    f=np.asarray(trace['force']);q=np.asarray(trace['qpos']);on,hits=events(f)
    m,d,ids,vertices=dry_geom();mg=sim().mg
    rows=[]
    for side in (0,1):
        marks=np.flatnonzero(hits[:,side])
        for a,b in zip(marks[:-1],marks[1:]):
            if a<45 or b-a<25 or b-a>98:continue
            target=f[a:b,side];idx=np.flatnonzero(~on[a:b,side])
            if not len(idx):continue
            release=a+int(idx[0])
            if release+7>=len(q) or release-a<12:continue
            # Measure early swing clearance. A sole site high above the ground can hide mesh contact.
            heights=np.array([minimum(m,d,q[k],[ids[side]],[vertices[side]])[0] for k in [release+1,release+3,release+5]])
            rebound=f[release:release+7,side]
            early=q[a+2:a+max(5,round(.4*(b-a))),11+17*side]
            k=-np.degrees(early)
            window=target[:max(4,int(.1*(b-a)))]
            slope=np.max(np.diff(np.r_[f[a-2:a,side],window]))
            rows.append([*heights*1000,np.max(rebound)/mg,np.sum(rebound>=20),np.mean(np.maximum(0,10-k)),np.mean(k<2.),
                         np.mean(window)/mg,slope/mg,np.mean(f[a:a+4,1-side])/mg])
    if not rows:return None
    x=np.asarray(rows)
    # Keep per-stride diagnostics, including the low-clearance tail.
    h=np.maximum(0.,np.array([1.7,6.,15.])-x[:,:3])/[1.7,6.,15.]
    risk=np.minimum(np.max(h,1),3)+np.minimum(x[:,3]/.08,3)+np.minimum(x[:,4],3)*.35
    return dict(n=len(rows),mean=x.mean(0).tolist(),minimum_mm=x[:,:3].min(0).tolist(),toe_risk=float(.6*np.mean(risk)+.4*np.max(risk)),
       scrape=int(np.sum(x[:,4]>0)),locked=float(np.mean(x[:,6])),bend=float(np.mean(x[:,5])/10),
       collision=float(np.mean(np.maximum(0,x[:,7]-.65)+.45*np.maximum(0,x[:,8]-.6)+.4*np.maximum(0,.68-x[:,9]))))
def packet_release(job):
    i,n,w=job
    e=sim();restore(e,i);obj=SimpleNamespace(e=e);init_lane(obj)
    row,x=_original_sweep((i,n,w,True))
    assert row['split']=='train' and row['hash']==arr(bank('train')['state'][i])
    if not row['ok']:return row,None
    q=np.asarray(x['qpos'])[:,[6,11,12,23,28,29]].reshape(-1,2,3)
    a=features(np.degrees(q)*[1.,-1.,1.],x['force'],np.asarray(x['heel']),obj.leg,e.mg/9.81,(2. if n>=500 else 1.,e.d.time))
    ref=desired();assert a is not None
    dc=(a['curves']-ref['curves'])/np.array(P['tol'][:4])[None,:,None]
    ds=(a['scalars']-ref['scalars'])/np.array(P['tol'][4:])
    np.testing.assert_allclose(np.c_[np.sqrt(np.mean(dc*dc,-1)),abs(ds)],np.asarray(row['side'])/P['tol'],rtol=2.e-9,atol=1.e-10)
    row.update(release=release_profile(x))
    return row,np.concatenate([dc.flatten(),ds.flatten(),[(row['speed']-.9)/.09,row['drift']/.42]])
def features_early(w,x):
    a=np.tanh(np.tanh(x@w[0].T+w[1])@w[2].T+w[3])
    return np.c_[a,np.ones(len(a))]
def prepare(w,k,seq,anchor):
    beta,report=tb.fit_transfer(w,k,seq)
    u,p,kn,force,z=ex.observations(w,seq)
    first=features_early(w,np.vstack([s['obs'][:75] for s in seq]))
    t=ex.pulse(p,.482,.07)
    r=ex.pulse(p,.57,.078)
    a=ex.pulse(p,.31,.12)
    b=ex.pulse(p,.105,.16)
    custom=[]
    # Add a brief flexor burst at lift-off and a separate heel-loading direction.
    for components in [[(r,{12:.26,4:.09,5:-.19,11:-.13}),(t,{3:.21,2:.1,9:-.12})],
                       [(a,{8:-.23,9:-.33,7:.17,3:.13}),(b,{3:.23,2:.12,8:-.18,9:-.14,6:-.08})]]:
        y=np.zeros_like(z)
        for gate,mus in components:
            for m,amp in mus.items():y[:,:,m]+=ex.logit_change(z[:,:,m],gate*amp)
        custom.append(y.reshape(len(u),26))
    G=u.T@u/len(u)+np.eye(129)*.00048
    fit=np.linalg.solve(G,u.T@np.concatenate(custom,1)/len(u)).reshape(129,2,26).transpose(1,2,0)
    beta=np.concatenate([beta,fit],axis=0)
    flat=beta.reshape(-1,129).T
    penalty=first.T@first/len(first)
    proj=np.linalg.solve(G+anchor*penalty,G)
    result=proj@flat
    def rms(d):return float(np.sqrt(np.mean(d**2)))
    report.update(anchor=anchor,anchor_frames=len(first),pre_rms=[rms(first@flat),rms(first@result)],steady_rms=[rms(u@flat),rms(u@result)],
        channels=CHANNELS+['swing_clearance','support_flexion'])
    assert rms(first@result)<=rms(first@flat)+1.e-9
    return result.T.reshape(beta.shape).copy(),report
def new_actor(w,beta,x):
    assert x.shape==(len(CHANNELS)+2,) and np.isfinite(x).all()
    return ex.project_finite(w,beta,x,ex.GROUPS)
def check_train(tag):
    assert require_worker() in ('A','B')
    w=weights(Path('servers',tag[6],'output/candidates',tag,'latest.npz'))
    ids=read('queue/stride.json')['normal']
    with concurrent.futures.ProcessPoolExecutor(4,mp_context=multiprocessing.get_context('fork'),initializer=init_worker) as pool:
        build=list(pool.map(_original_sweep,[(i,350,w,True) for i in ids[:8]]))
        seq=[s for r,s in build if r['ok']];beta,report=prepare(w,2,seq,2.)
        vals=[(0.,0.),(.65,0.),(0.,.65),(.65,.65),(1.25,.65),(-.65,0.),(0.,1.25)]
        jobs=[(i,420,new_actor(w,beta,np.r_[np.zeros(12),x,y])) for x,y in vals for i in ids[10:14]]
        rows=list(pool.map(packet_release,jobs))
    print(tag,'anchor',np.round(report['pre_rms']+report['steady_rms'],4))
    for k,trial in enumerate(vals):
        keep=[r for r,y in rows[4*k:4*k+4] if r['ok'] and r['release']]
        if keep:print(trial,len(keep),np.round(np.mean([[a['release']['toe_risk'],a['release']['locked'],a['release']['collision'],*np.array(a['err'])[[1,3,4]]] for a in keep],0),3))
    put('logs/toe-'+tag+'.json',dict(role='diagnostic',split='train',fit=ids[:8],hold=ids[10:14],report=report,coords=vals,results=[r for r,v in rows],steps=sum(r['nsub'] for r,v in build+rows)))
if __name__=='__main__':
    for tag in sys.argv[1:]:check_train(tag)
