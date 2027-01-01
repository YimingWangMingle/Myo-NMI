"""Resolve the two simultaneously measured foot forces around an onset in a training trajectory."""
from host_gate import require_worker
require_worker()
from provenance import producer,evidence_digest
from moment_study import *
import share_window as sw
CENTERS=np.array([-.10,-.023,.052,.19,.355,.462,.554,.720])
SPREAD=np.array([.071,.045,.055,.117,.088,.047,.071,.119])
K=len(CENTERS);DIM=13*K
def signals_at(phase,offset):
    x=(phase[:,:,None]-CENTERS+offset+.5)%1.-.5
    basis=np.exp(-.5*(x/SPREAD)**2)
    return basis/basis.sum(2,keepdims=True)
def recruitment(w,seq,c):
    # Only the labels use the period between two recorded events. The learned human actor keeps its 67 inputs.
    X=[];Y=[];U=[];early=[]
    for d in seq:
        p=cycles(d);valid=np.isfinite(p).all(1)
        if valid.sum()<60:continue
        X.extend(d['obs'][valid]);early.extend(d['obs'][:56])
        Y.extend(signals_at(p[valid],c['shift']))
        U.extend(d['action'][valid])
    X=np.array(X,dtype=float);U=np.array(U).reshape(len(X),2,13);Y=np.array(Y)
    initial=np.asarray(early,dtype=float)
    assert X.shape[1]==67 and len(X)>100 and np.isfinite(U).all()
    F=features_early(w,X);keep=features_early(w,initial)
    # Reweight the intended preactivation changes for partially saturated muscles.
    sat=np.einsum('nsk,nsm->km',Y,np.abs(U)**3)/Y.sum((0,1))[:,None]
    weight=(1.+2.2*sat)*np.array([.18,.19,.87,1.,.79,.84,.79,.82,1.,1.,1.,1.,1.])
    cov=F.T@F/len(F)+c['guard']*keep.T@keep/len(keep)+np.eye(129)*c['ridge_fit']
    B=np.linalg.solve(cov,F.T@Y.reshape(len(X),-1)/len(X))
    fit=F@B
    b=np.zeros((K,13,2,13,129))
    for side in (0,1):
        for j in range(13):b[:,j,side,j,:]=weight[:,j,None]*B[:,K*side:K*(side+1)].T
    return b.reshape(DIM,26,129),dict(frames=len(X),phase_rmse=np.sqrt(np.mean((fit-Y.reshape(len(X),-1))**2)),saturation=sat),np.vstack((X[::6],initial[::4]))
def foot_reference():
    assert require_worker() in ('A','B')
    r=read('logs/sharing/audit.json');assert r['source']==evidence_digest('src/share_window.py',r['source'],'grid')
    assert r['additional']==0 and not r['ppo'] and len(r['subjects'])==7
    # Same filter, no fitted phase offset. Use the equal-subject, side-specific average.
    curve=np.mean([q['curve'] for q in r['subjects']],0)
    assert curve.shape==(2,9,18) and np.isfinite(curve).all()
    return dict(split='development subjects',n=7,reference=sha('reference/dev_reference.npz'),phase=sw.STEPS.tolist(),
        curve=curve.tolist(),signals=sw.SERIES,weights=sw.METRICS,metrics=r['human'],source=r['source'])
def sample(job):
    i,n,w=job
    assert i in read('queue/stride.json')['legal'] and n>=210
    r,d=serialize_sweep((i,n,w,True))
    if not r['ok']:return r,None
    assert r['split']=='train' and sim().suit is None and r['hash']==arr(bank('train')['state'][i])
    q=np.array(d['qpos'])
    a=np.degrees(q[:,[6,11,12,23,28,29]].reshape(-1,2,3))*[1.,-1.,1.]
    u,j,t,p=sw.windows(d['force'],a,sim().mg,(100 if n>=500 else 50,n))
    if set(j)!={0,1}:return dict(r,ok=False,detail='no complete exchanges on one or both sides'),None
    avg=np.stack([u[j==k].mean(0) for k in [0,1]])
    stats=sw.metrics(u)
    mid=np.stack([stats[j==k].mean(0) for k in [0,1]])
    end=min(n//2,134)
    speed=(q[-1,0]-q[-end-1,0])*HZ/end
    drift=(q[-1,2]-q[-end-1,2])*HZ/end
    assert np.isfinite(np.r_[avg.ravel(),mid.ravel(),speed,drift]).all()
    r.update(sharing=mid,pairs=[int((j==k).sum()) for k in [0,1]],end_speed=speed,end_drift=drift)
    return r,avg
def residuals(r,y,c):
    assert r['ok'] and y.shape==(2,9,18) and c['split']=='train'
    ref=c['signals']
    a=y-np.asarray(ref['curve'])
    m=np.asarray(r['sharing'])-ref['metrics']
    # Both legs are measured, including measured trailing force, instead of assuming opposite half-cycle.
    weight=np.sqrt([.06,.06,.1,.25,.51,1.,1.45,1.4,1.4,1.35,1.3,1.25,1.,.88,.83,.76,.68,.6])
    weight/=np.linalg.norm(weight)
    force=(a[:,:2]*weight/np.sqrt(2.)).ravel()
    joint=(a[:,[3,4,5,6,7,8]]*weight/np.sqrt(2.)).transpose(1,0,2)
    errors=np.asarray(r['side'])/P['tol']
    time=np.asarray([r['speed']-.895,r['end_speed']-.895,r['drift'],r['end_drift']])
    width=m[:,[1,2]]/[89.,38.]
    return np.r_[force/.17,(joint[:2]/10.).ravel(),(joint[2:4]/25.).ravel(),(joint[4:]/12.).ravel(),
        width.ravel(),(errors*[.42,1.,.48,1.,.9,.81,.64]).ravel()/np.sqrt(2.),time/[.078,.085,.205,.099]]
def grade_packet(r,y,c):
    if not r['ok']:return 206.+46.*(1.-r['steps']/r['limit'])+24.*(r['clearance']<0)
    err=np.asarray(r['side'])/P['tol']
    x=.63*err.max(0)+.37*err.mean(0)
    d=residuals(r,y,c)
    gait=x@c['weights']
    df=np.linalg.norm(d[:72])
    knee=np.linalg.norm(d[72:144])
    mix=np.linalg.norm(d[-22:-18])
    loss=gait+2.85*df+1.55*knee+.88*mix
    side=abs(r['drift']);speed=.42*r['speed']+.58*r['end_speed']
    return float(min(185.,loss+min(45.,13.*r['repeated'])+19.*abs(speed-.89)+55.*max(0.,abs(speed-.9)-.125)
        +2.25*side+17.*max(0.,side-.07-.01*r['steps']/HZ)+4.*abs(r['end_drift'])+65.*max(0.,.026-r['clearance'])))
def score_group(group,c):
    a=[grade_packet(r,y,c) for r,y in group]
    return .8*float(np.mean(a))+.2*float(max(a))
def descriptor(group):
    goodrows=[r for r,y in group if r['ok']]
    if not goodrows:return None
    v=np.mean([.42*r['speed']+.58*r['end_speed'] for r in goodrows])
    x=np.mean([np.mean(np.asarray(r['sharing'])[:,2]) for r in goodrows])
    return float(v),float(x)
def summarize(group):
    r=profile(group)
    d=descriptor(group)
    if d:r.update(avg_speed=d[0],sharing=d[1])
    return r
