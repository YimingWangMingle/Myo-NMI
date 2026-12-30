"""Independent human policy perturbations for anticipatory knee flexion.
The learned regressors below are folded into the affine output weights. They are never
evaluated as a controller, and never add a channel to either the policy or the critic.
"""
import stride_search as lib
from stride_search import *
_original_sweep=lib.sweep
_original_metric=lib.metric
_original_project=lib.project
def response_direction(w,k,n):
    """Regress symmetric state-dependent loading templates on existing actor features."""
    X=[];Y=[]
    for s in n:
        signal=s['obs'];f=s['force'];a=s['action'];q=np.asarray(s['qpos'])
        on,hits=events(f);phase=np.zeros((len(a),2));ok=np.zeros_like(phase,dtype=bool)
        for side in range(2):
            idx=np.flatnonzero(hits[:,side])
            for u,v in zip(idx[:-1],idx[1:]):
                if not 34<=v-u<=85:continue
                phase[u:v,side]=np.arange(v-u)/(v-u);ok[u:v,side]=True
        keep=np.flatnonzero(ok.all(1))
        if not len(keep):continue
        p=phase[keep];knee=-np.degrees(q[keep][:,[11,28]])
        bend=np.clip((10.-knee)/10.,0.,1.)
        def pulse(mu,scale):
            return np.exp(-.5*((np.mod(p-mu+.5,1.)-.5)/scale)**2)
        actuations=.5+.5*a[keep].reshape(-1,2,13)
        # Labels can use a completed stride, but the regressors only take causal hidden features.
        parts=[pulse(.954,.065),pulse(.045,.075),bend*pulse(.17,.12),pulse(.44,.082),pulse(.59,.093),
            pulse(.8,.08),np.clip(actuations[:,:,8]-.55,0,1)*2.*bend,pulse(.34,.13),bend*on[keep]]
        assert 4<=k<=len(parts)
        y=np.stack(parts[:k],axis=2)
        X.extend(signal[keep]);Y.extend(y.reshape(len(y),2*k))
    beta,loss,sat=basis_fit(w,np.asarray(X,'f'),np.asarray(Y),len(X)*.0009)
    return beta.reshape(129,2,k),dict(observations=len(X),phase_rmse=np.sqrt(loss),saturation=sat)
def response_project(w,direction,z,muscles):
    z0=z.copy()
    # "Zero residual" must be bit-identical to the unmodified policy.
    for j,m in enumerate(muscles):
        if m==8:z0[:,j]*=1.80
        if m==9:z0[:,j]*=1.35
        if m in (10,11,12):z0[:,j]*=.65
        if m in (0,1):z0[:,j]*=.37
    return _original_project(w,direction,z0,muscles)
def response_sweep(job):
    i,limit,w,record=job
    if record:return _original_sweep(job)
    r,s=_original_sweep((i,limit,w,True))
    if not r['ok']:return r
    q=np.asarray(s['qpos']);f=s['force'];a=.5+.5*s['action'].reshape(-1,2,13)
    on,hits=events(f)
    knee=lowpass(-np.degrees(q[:,[11,28]]),6);v=lowpass(f,15)/sim().mg
    errors=[];extreme=0
    for j in (0,1):
        ids=np.flatnonzero(hits[:,j]);ids=ids[ids>=(100 if limit>=500 else 50)]
        for u,t in zip(ids[:-1],ids[1:]):
            if not 32<=t-u<=88:extreme+=1;continue
            grid=np.linspace(u,t,101);x=np.arange(len(q))
            bend=np.interp(grid,x,knee[:,j]);force=np.interp(grid,x,v[:,j])
            y=desired()['curves'][j]
            z=(force-y[3])/P['tol'][3]
            # Assess contact acceptance, early extension and the complete stance, not one frame.
            d=(bend-y[1])/P['tol'][1]
            locked=np.mean(bend[:41]<1.5)
            local=np.sqrt(np.mean(z[:13]**2));impulse=abs(np.mean(z[:23]))
            support=np.sqrt(np.mean(d[:42]**2));push=np.sqrt(np.mean(z[42:65]**2))
            co=np.mean(np.minimum(a[u:t,j,[2,3]].mean(0),a[u:t,j,[8,9]].mean(0)))
            errors.append([local,impulse,support,push,locked,co])
    if not errors:r['ok']=False
    else:r.update(load=np.mean(errors,0),unusual=extreme)
    return r
def response_metric(r,w):
    base=_original_metric(r,w)
    if not r['ok']:return base
    local,impulse,knee,push,locked,co=r['load']
    return base+.23*local+.16*impulse+1.35*knee+.14*push+.72*locked+.1*co+1.5*r['unusual']
def use():
    lib.directions=response_direction;lib.project=response_project
    lib.sweep=response_sweep;lib.metric=response_metric
def settings(seed,p,v,trial):
    spec=plan(seed,p,v['normal'],v['hard'],trial)
    index=trial%4
    spec.update(knots=[7,6,9,8][index],muscles=[[2,3,8,9,6,7],[2,3,8,9,10,11,12],[0,1,2,3,6,7,8,9,10,11,12],[2,3,6,7,8,9,10,11,12]][index],
       scale=[.24,.32,.20,.43,.15][(trial//2)%5],horizon=280+20*((trial//4)%2),population=40,
       epochs=14+2*((trial//4)%3),replicas=4,method='contact response',source=sha('src/load_response.py'))
    return spec
