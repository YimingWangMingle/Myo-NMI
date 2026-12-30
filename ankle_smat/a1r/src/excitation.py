"""Actuator saturation study. Fit incremental muscle commands to logged training features, offline only."""
import contact_fit as base
from contact_fit import *
from load_response import _original_sweep
GROUPS=['single_joint_flexion','double_joint_flexion','stance_support','push_off','progression']
def pulse(x,t,s):return np.exp(-.5*((np.mod(x-t+.5,1.)-.5)/s)**2)
def observations(w,seq):
    X=[];phase=[];knee=[];force=[]
    for t in seq:
        f=t['force'];x=t['obs'];q=np.asarray(t['qpos']);events0=events(f)[1]
        for j in (0,1):
            ids=np.flatnonzero(events0[:,j]);keep=[(u,v) for u,v in zip(ids[:-1],ids[1:]) if 33<=v-u<=89]
            if not keep:break
        else:
            frac=np.full((len(x),2),np.nan)
            for j in (0,1):
                ids=np.flatnonzero(events0[:,j])
                for u,v in zip(ids[:-1],ids[1:]):
                    if 33<=v-u<=89:frac[u:v,j]=np.arange(v-u)/(v-u)
            keep=np.isfinite(frac).all(1)
            X.append(x[keep]);phase.append(frac[keep]);force.append(f[keep]/sim().mg)
            knee.append(-np.degrees(q[keep][:,[11,28]]))
    if not X or sum(len(x) for x in X)<129:raise ArithmeticError('insufficient completed training cycles for saturation study')
    x=np.vstack(X);p=np.vstack(phase);k=np.vstack(knee)
    h=np.tanh(np.tanh(x@w[0].T+w[1])@w[2].T+w[3])
    z=(h@w[4].T+w[5]).reshape(len(x),2,13)
    return np.c_[h,np.ones(len(h))],p,k,np.vstack(force),z
def logit_change(z,signal):
    # Use an additive excitation target even when the parent's local tanh derivative is near zero.
    step=np.clip(signal,-.48,.48)
    target=np.arctanh(np.clip(np.tanh(z)+step,-.998,.998))
    move=np.where(step>0,np.maximum(0.,target-z),np.minimum(0.,target-z))
    # Taper to zero at phase-window edges. No change at zero requested shift.
    return np.clip(move,-4.,4.)*np.clip(abs(step)/.02,0.,1.)
def fit_directions(w,k,seq):
    X,p,knee,f,z=observations(w,seq)
    y=desired()['curves']
    target_k=np.column_stack([np.interp(p[:,j]*100,np.arange(101),y[j,1]) for j in range(2)])
    target_v=np.column_stack([np.interp(p[:,j]*100,np.arange(101),y[j,3]) for j in range(2)])
    loading=np.clip((target_k-knee)/12.,-.5,1.)
    collision=np.clip((f-target_v)/.75,-1.,1.)
    gates=[pulse(p,.945,.054),pulse(p,.048,.072),pulse(p,.208,.116),pulse(p,.385,.09),pulse(p,.52,.083),pulse(p,.795,.085)]
    assert 4<=k<=len(gates)
    ref=.25+.75*np.clip(loading,0.,1.)
    controls=[{3:.29,9:-.25},{2:.18,8:-.30,7:.10,6:-.06},{9:-.2,2:.22,3:.11,6:-.09,7:.07},{10:.18,11:.27,12:-.15,4:-.08},{7:.22,6:-.16,2:-.04}]
    # One pair of output changes per phase window and muscle group. Cross-hip compensation uses only muscle excitations.
    design=[]
    for i,g in enumerate(gates[:k]):
        for m,coef in enumerate(controls):
            a=g.copy()
            if i in (1,2,3) and m<3:a*=ref
            if m==2:a*=np.clip(.65+.35*collision,.2,1.)
            v=np.zeros_like(z)
            for idx,delta in coef.items():v[:,:,idx]=logit_change(z[:,:,idx],a*delta)
            design.append(v.reshape(len(X),26))
    labels=np.concatenate(design,1)
    reg=X.T@X+np.eye(129)*.0005*len(X)
    beta=np.linalg.solve(reg,X.T@labels).reshape(129,len(design),26).transpose(1,2,0).copy()
    np.testing.assert_array_equal(np.isfinite(beta),True)
    return beta,dict(observations=len(p),mean_abs_delta=float(np.mean(np.abs(labels))),ridge_rmse=float(np.sqrt(np.mean((X@beta.reshape(len(design)*26,129).T-labels)**2))),
        saturation=(np.abs(np.tanh(z))>.95).mean((0,1)),mean_knee_load=float(np.mean(knee[p<.38])),groups=GROUPS,method='finite excitation targets before tanh')
def project_finite(w,beta,z,groups):
    assert groups==GROUPS and len(beta)==len(z) and beta.shape[1:]==(26,129)
    v=(z@beta.reshape(len(z),-1)).reshape(26,129)
    return (*w[:4],(w[4]+v[:,:128]).astype('f'),(w[5]+v[:,128]).astype('f'))
def spec(path,v,j,seed):
    x=base.spec_for(path,v,j,seed)
    x.update(knots=[5,6,4][j%3],groups=GROUPS,basis='finite excitation',finite=sha('src/excitation.py'),
       scale=[.19,.32,.26,.42][j%4],radius=[.09,.14,.06,.2,.125][(j//2)%5],epochs=[11,13,15][j%3])
    return x
def configure():
    base.response_direction=fit_directions;base.tempo.policy=project_finite
def search_finite(folder,path,c):
    assert c['finite']==sha('src/excitation.py') and c['groups']==GROUPS and c['basis']=='finite excitation'
    return base.search(folder,path,c)
