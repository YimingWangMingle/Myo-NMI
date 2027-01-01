"""Bounded, joint-specific muscle recruitment templates for fitting the original human output layer."""
from host_gate import require_worker
require_worker()
import muscle_axis as axis
from toe_release import ex,features_early
from training_buffer import align,serialize_sweep
from wave_fit import *
from guarded_transfer import checked_packet
TEMPLATES=[(1,.897,.066,-19.),(1,.974,.062,-18.),(1,.066,.074,-22.),(1,.202,.112,-21.),(1,.357,.081,-17.),(1,.477,.064,17.),
           (0,.892,.087,17.),(0,.061,.111,-15.),(0,.438,.084,21.),(0,.678,.11,25.),
           (2,.946,.060,-15.),(2,.1,.1,17.),(2,.33,.087,-18.),(2,.448,.07,-26.),(2,.55,.063,21.),
           (3,.485,.055,1.2)]
NAMES_AXIS=[f'axis_{j}_{h:.3f}' for j,h,w,a in TEMPLATES]
def isometric(q):
    m=axis.metadata()[0];d=mj.MjData(m);mat=[]
    for pos in q:
        d.qpos[:]=pos
        mj.mj_fwdPosition(m,d)
        J,N,raw=axis.Jacobian(d)
        mat.append(axis.two_legs(J*axis.gains(d,True)[:,None]))
    return np.array(mat)
def cycles(t):
    hits=events(t['force'])[1]
    p=np.full((len(hits),2),np.nan)
    for j in (0,1):
        idx=np.flatnonzero(hits[:,j])
        for u,v in zip(idx[:-1],idx[1:]):
            if 33<=v-u<=89:p[u:v,j]=np.arange(v-u)/(v-u)
    return p
def inverse(J,ctrl,goal):
    # Scale each axis and suppress off-axis movement. The box bounds apply to excitation increments.
    # No generalized forces are applied to a simulator.
    scales=np.array([12.,10.,12.,1.8])
    effort=np.array([0.,0.,.9,1.4,.85,.9,.8,.78,.9,.85,.84,.98,.9])
    assert goal.shape[:-1]==ctrl.shape[:-1] and J.shape[-2:]==(4,13)
    J=J/scales[:,None]*effort
    target=goal/scales
    reg=1.9**2*np.eye(4)
    step=np.zeros_like(ctrl)
    for _ in range(4):
        remaining=target-(J@step[...,None])[...,0]
        # Weighted pseudoinverse in the free subspace.
        grad=(np.swapaxes(J,-1,-2)@remaining[...,None])[...,0]
        move=step*effort+ctrl
        free=~(((move<=.004)&(grad<0))|((move>=.996)&(grad>0)))
        m=J*free[...,None,:]
        correction=np.swapaxes(m,-1,-2)@np.linalg.solve(m@np.swapaxes(m,-1,-2)+reg,remaining[...,None])
        delta=correction[...,0]
        step=np.maximum(-ctrl/np.maximum(effort,.01),np.minimum((1.-ctrl)/np.maximum(effort,.01),step+delta))
    u=np.clip(step*effort,-.36,.36)
    assert np.isfinite(u).all() and (ctrl+u).min()>=-1e-8 and (ctrl+u).max()<=1+1e-8
    return u
def fit_axes(w,k,seq,anchor=1.):
    X=[];phase=[];q=[]
    for t in seq:
        p=cycles(t);valid=np.isfinite(p).all(1)
        # Each label is estimated at an observed training pose. We do not interpolate physical states.
        ids=np.flatnonzero(valid)[::2]
        if not len(ids):continue
        X.extend(t['obs'][ids]);phase.extend(p[ids]);q.extend(np.asarray(t['qpos'])[ids])
    if len(X)<100:raise ArithmeticError('incomplete training coverage')
    X=features_early(w,np.array(X));p=np.array(phase)
    first=features_early(w,np.vstack([s['obs'][:70] for s in seq]))
    J=isometric(q)
    z=(X[:,:128]@w[4].T+w[5]).reshape(len(X),2,13)
    ctrl=.5+.5*np.tanh(z)
    lead=[.029,.055,.006][k-1]
    labels=[];diagnostic=[]
    for idx,(a,pos,width,value) in enumerate(TEMPLATES):
        target=np.zeros(p.shape+(4,));gate=ex.pulse(p,pos-lead,width)
        target[:,:,a]=value*gate
        delta=inverse(J,ctrl,target)
        pred=(J@delta[...,None])[...,0]
        changes=ex.logit_change(z,delta*2.)
        y=(np.tanh(z+changes)-np.tanh(z))*.5
        reached=(J@y[...,None])[...,0]
        strong=gate>.7
        if not strong.any():raise ArithmeticError('missing support region')
        diagnostic.append(dict(phase=pos-lead,axis=a,peak=value,requested=target[strong].mean(0),
            bounded=pred[strong].mean(0),implied=reached[strong].mean(0)))
        labels.append(changes.reshape(len(X),26))
    Y=np.stack(labels,1).reshape(len(X),-1)
    C=X.T@X/len(X)+np.eye(129)*.00045
    E=first.T@first/len(first)
    base=X.T@Y/len(X)
    beta=np.linalg.solve(C+anchor*E,base)
    pred=X@beta
    assert np.isfinite(beta).all()
    nxt=beta.reshape(129,len(labels),26).transpose(1,2,0).copy()
    stats=dict(source='isometric muscle gain projected onto the equality tangent space',frames=len(X),rms=np.sqrt(np.mean((pred-Y)**2)),
      onset=np.sqrt(np.mean((first@beta)**2)),response=np.sqrt(np.mean(pred**2)),lead=lead,anchor=anchor,actions=diagnostic)
    return nxt,stats
def apply_axes(w,beta,coeff):
    assert coeff.shape==(len(TEMPLATES),) and np.isfinite(coeff).all()
    return ex.project_finite(w,beta,coeff,ex.GROUPS)
def audit(name):
    assert require_worker() in ('A','B')
    ids=read('queue/stride.json')['normal']
    p=Path('servers',name[6],'output/candidates',name,'latest.npz')
    w=weights(p);choices=np.zeros((12,16))
    for j,sig in enumerate([.4,.9,1.5,-.7],1):choices[j,1:5]=sig
    for j,sig in enumerate([.4,1.,1.7],5):choices[j,:3]=sig
    for j,sig in enumerate([.4,.88,1.3,-.7],8):choices[j,[0,1,2,3,4,10,13,14,15]]=np.array([1.,.8,.46,.88,.62,.5,.6,.5,.4])*sig
    with concurrent.futures.ProcessPoolExecutor(4,mp_context=multiprocessing.get_context('fork'),initializer=init_worker) as pool:
        first=list(pool.map(serialize_sweep,[(i,350,w,True) for i in ids[:8]]))
        b,stat=fit_axes(w,1,[t for r,t in first if r['ok']],.55)
        sets=ids[10:14]
        data=list(pool.map(checked_packet,[(i,320,apply_axes(w,b,c)) for c in choices for i in sets]))
    print(name,'peak',np.round([t['implied'][t['axis']] for t in stat['actions']],1))
    for j in range(len(choices)):
        ok=[r for r,v in data[j*4:j*4+4] if r['ok'] and r['release']]
        if len(ok):print(j,len(ok),np.round(np.mean([[*np.array(r['err'])[[1,3,4]],r['release']['locked'],r['release']['bend']] for r in ok],0),3))
    put(f'logs/axis-bracket-{name}.json',dict(role='train-only probe',model=sha(p),source=sha('src/axis_basis.py'),fit=ids[:8],probes=sets,delta=choices,
        stats=stat,rows=[r for r,v in data],steps=sum(r['nsub'] for r,v in first+data)))
if __name__=='__main__':
    for n in sys.argv[1:]:audit(n)
