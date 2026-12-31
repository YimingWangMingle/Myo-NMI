"""Individually address each muscle's excitation over a stride using the parent's existing hidden features."""
from exchange_study import *
import exchange_basis as two_feet
STEPS=8
WIDTH=13*STEPS+28
COMPONENTS=EXCHANGE+[f'muscle_{k}_phase_{i}' for i in range(STEPS) for k in range(13)]
def kernel(p,offset):
    # A periodic cubic B-spline only in the regression targets, never in the policy.
    x=STEPS*((p[:,:,None]-np.arange(STEPS)[None,None,:]/STEPS+offset+.5)%1.-.5)
    u=np.abs(x)
    w=np.where(u<=1.,(4.-6.*u**2+3.*u**3)/6.,np.maximum(0.,2.-u)**3/6.)
    np.testing.assert_allclose(w.sum(2),1.,atol=1.e-12)
    return w
def build_field(w,c,seq):
    effects,report=fit_exchange(w,c,seq)
    xs=[];ps=[];early=[]
    for d in seq:
        p=cycles(d);valid=np.isfinite(p).all(1)
        if not np.any(valid):continue
        xs.append(d['obs'][valid]);ps.append(p[valid]);early.append(d['obs'][:52])
    phi=features_early(w,np.concatenate(xs));prefix=features_early(w,np.concatenate(early))
    z=(phi[:,:128]@w[4].T+w[5]).reshape(-1,2,13)
    timing=kernel(np.vstack(ps),c['offset'])
    shape=(1.+.74*np.abs(np.tanh(z))**3)
    scale=np.array([.113,.12,.79,.84,1.04,1.02,.69,.82,1.36,.94,.98,.72,1.32])
    strength=np.clip(shape*scale,.05,2.25)
    reg=phi.T@phi/len(phi)+np.eye(129)*c['spline_penalty']+c['regularization']*prefix.T@prefix/len(prefix)
    signal=(timing[:,:,:,None]*strength[:,:,None,:]).reshape(len(z),-1)
    result=np.linalg.solve(reg,phi.T@signal/len(phi))
    rms=np.sqrt(np.mean((phi@result-signal)**2,0))
    directions=np.zeros((WIDTH,26,129))
    directions[:28]=effects
    for i in range(STEPS):
        for k in range(13):
            for side in (0,1):
                directions[28+13*i+k,k+side*13]=result[:,(side*STEPS+i)*13+k]
    assert np.isfinite(directions).all()
    return directions,dict(report,signals=rms,width=WIDTH,offset=c['offset'],spline_penalty=c['spline_penalty'])
def corrected_actor(w,beta,z):
    assert len(z)==WIDTH and beta.shape==(WIDTH,26,129) and np.isfinite(z).all()
    return ex.project_finite(w,beta,z,ex.GROUPS)
def make_plan(path,v,j,seed):
    c=plan_exchange(path,v,j,seed);k=j%4
    c.update(groups=COMPONENTS,field=sha('src/feedback_field.py'),outer=sha('src/consistent_run.py'),family=sha('src/consistent_study.py'),
        method_detail='independent muscle response with repeated matched cohorts and an incumbent on each panel',
        focus=['load','trajectory','speed','timing'][k],spline_penalty=[.00015,.00038,.00028,.00012][k],offset=[.03125,-.03,0.,.055,.01][j%5],
        regularization=[.12,.38,.066,.21,.088,.74][j%6],count=32,epochs=[66,72,60,78][k],
        radius=[.21,.236,.182,.24][k],scale=[.062,.084,.057,.095][k],cycle_window=6,
        weights=[[.14,3.14,.33,5.3,1.63,.58,.7],[.18,4.7,.27,3.91,1.57,.45,.66],[.17,2.68,.3,4.7,2.25,.95,.98],[.22,2.84,.43,4.78,1.84,.81,1.2]][k])
    c.pop('population')
    return c
def validate_field(c):
    validate_exchange(dict(c,groups=EXCHANGE,population=40))
    assert c['groups']==COMPONENTS and c['field']==sha('src/feedback_field.py') and c['outer']==sha('src/consistent_run.py') and c['family']==sha('src/consistent_study.py')
    assert c['count']==32 and c['cycle_window']==6 and c['epochs'] in (60,66,72,78) and 'population' not in c
    assert abs(c['offset'])<.065 and 0<c['spline_penalty']<.002 and c['workers']==8
def objective_field(r,x,c):
    if not r['ok']:return 80.+14*(1-r['steps']/r['limit'])+9*(r['clearance']<-1.e-8)
    a=np.array(r['side'])/P['tol'];ratio=a.max(0)*.57+a.mean(0)*.43
    error=np.minimum(ratio,9.)-.61*np.minimum(1.,ratio)
    d=x[:808].reshape(2,4,101)
    def norm(a):return np.linalg.norm(a,axis=-1).max()/np.sqrt(a.shape[-1])
    knee=norm(d[:,1,5:46]);lift=norm(d[:,3,np.r_[0:7,47:61,98:101]])
    # Distinguish directional drift from the 20 ms velocity snapshot.
    speed=abs(r['speed']-.9);drift=abs(r['drift']);lat=drift/max(1.,r['steps']/HZ)
    motion=9.*speed+58.*max(0.,speed-.046)+8.*lat+4.8*max(0.,drift-.13-.013*r['steps']/HZ)
    safety=4.5*min(4,r['repeated'])+23.*max(0.,.025-r['clearance'])
    if r.get('release'):safety+=.86*r['release']['toe_risk']+.48*r['release']['scrape']
    return float(min(77.,c['weights']@error+1.1*knee+.73*lift+motion+safety))
def nudge(z,group,center,c):
    """Estimate a local displacement from paired, simultaneous trials, with no best phase shift."""
    # Signed differences use all valid +/- pairs, with speed and drift columns retained.
    n=len(center);ids=[j for j in range(4,18) if all(r['ok'] for r,y in group[j]+group[j+14])]
    if len(ids)<3 or not all(r['ok'] for r,y in center):return None,len(ids),0.
    raw=np.stack([[y for r,y in rows] for rows in [center]+[group[i] for i in ids]+[group[j+14] for j in ids]])
    x=cohort.wf.residual(raw,c['weights'])
    x[...,-2:]=raw[...,-2:]*[4.25,2.07]
    x=x.reshape(len(x),-1)/np.sqrt(n)
    a,b=np.split(x[1:],2)
    A=(a-b)/2.;du=(z[ids]-z[np.array(ids)+14])*.5;residual=x[0]
    damping=.17*np.sum((a+b-2*residual)**2,1)+.025*np.sum(A**2,1)+.012
    alpha=np.linalg.solve(A@A.T+np.diag(damping),A@residual)
    dz=-alpha@du
    f=min(1.,.86/(1.e-7+np.linalg.norm(dz)))
    return f*dz,len(ids),float(np.linalg.norm(residual)-np.linalg.norm(residual-f*alpha@A))
def probes(rng,state,gen,c,M):
    u=state['top'];du=state['direction'];m=state['momentum'];sd=state['scale']
    d=rng.standard_normal((14,WIDTH))
    d[:,:28]*=.52
    d*=np.array([.6,.91,1.4,.48,1.08,.73,1.16]*2)[:,None]*sd
    # Try concentrating the movement in two adjacent time bins while preserving bilateral control.
    phase=(gen*3)%STEPS
    for j in range(6):
        x=d[j,28:].reshape(STEPS,13)
        L=(phase+j)%STEPS
        x[[a for a in range(STEPS) if (a-L)%STEPS>1]]=0.
        x*=2.36
        d[j,:28]=0.
    for j in (6,7,8):
        d[j,28:]=0.
        d[j,:28]*=2.3
    if gen%3==1:
        for j in (9,10):
            d[j]=0.;d[j,j+17]=.29
    if gen%3==2:
        for j in [6,7]:
            d[j]=0.;d[j,[j%2,8+j%2]]=sd*3.55
    dx=np.vstack([u+.38*du,u+du,u+1.72*du,u+1.36*m,u+d,u-d])
    if np.linalg.norm(du)<1.e-6:
        dx[:4]=u+np.pad(direct()[[1,16,31,34]]*.57,((0,0),(0,WIDTH-28)))
    elif gen%6==0:dx[3]=u*.83
    return cohort.restrict(np.clip(dx,-2.4,2.4),M,c['radius'])
def rank_panel(rows,c):
    y=np.array([objective_field(r,x,c) for r,x in rows])
    return float(.84*y.mean()+.16*np.quantile(y,.82))
def advance_field(state,gen,z,groups,center,c):
    base=rank_panel(center,c)
    scores=[rank_panel(r,c) for r in groups]
    order=np.argsort(scores,kind='stable')
    j=int(order[0]);top=state['top']
    accepted=scores[j]+1.e-8<base
    shift=(z[j]-top) if accepted else np.zeros_like(top)
    delta,num,estimate=nudge(z,groups,center,c)
    adapt=np.average(z[order[:6]],weights=[6,5,4,3,2,1],axis=0)-top
    path=.64*state['momentum']+.93*shift
    if delta is None or estimate<=.001:delta=.62*adapt+.47*path
    else:delta=.81*delta+.19*adapt
    sd=np.clip(state['scale']*(1.095 if accepted else .765),.013,c['scale']*1.81)
    report=dict(idx=j if accepted else -1,first=base,winner=min(base,scores[j]),likelihood=scores,pairs=num,linear_estimate=estimate,
              scale=sd,accepted=accepted)
    return dict(top=z[j].copy() if accepted else top.copy(),direction=delta,momentum=path,scale=sd),report
