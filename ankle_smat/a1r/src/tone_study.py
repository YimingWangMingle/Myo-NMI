"""Identify speed-preserving changes to muscle coactivation on the training bank."""
from tonus import *
import anchor_study as previous_search
from contextlib import contextmanager
from toe_release import features_early
LABELS_TONE=['offset_'+str(i) for i in range(13)]+['timing_'+str(i) for i in range(13)]+['steering','lateral_speed']
# Timing responses are fit off-line. No externally supplied phase, reset identity or target is used at inference.
PAIRED=[
    (.907,.097,{2:.66,3:.44,9:-.47,6:-.35}),
    (.853,.101,{7:.63,8:.86,6:-.46,2:-.42}),
    (.96,.07,{4:-1.7,12:-2.1,11:.72,10:.39}),
    (.06,.12,{8:-2.35,9:-.65,7:.76,3:.9}),
    (.13,.113,{2:.91,7:.93,6:-.71,9:-.95}),
    (.275,.104,{2:.93,3:1.,8:-1.8,9:-1.1,7:1.23}),
    (.327,.10,{10:1.52,11:-1.08,5:-.62,12:.86}),
    (.417,.091,{11:1.3,10:.93,12:-1.45,5:1.04,4:-1.54}),
    (.525,.061,{6:.73,2:-1.14,3:-.87,7:-1.45,9:.84}),
    (.527,.088,{10:1.51,11:1.24,12:-1.43,4:-1.15}),
    (.641,.085,{7:.86,3:.99,8:-1.33,2:.37,9:-1.13}),
    (.728,.078,{2:.89,3:.94,8:-1.,9:-.78,7:-.9}),
    (.38,.163,{5:-1.41,4:.81,6:.6,7:-.73})
]
def plan_tone(path,v,j,seed):
    c=plan_branch(path,v,j,seed,None)
    k=j%4
    c.update(groups=LABELS_TONE,stage2=sha('src/tone_study.py'),framework=sha('src/anchor_study.py'),survey=sha('src/tonus.py'),
            method_detail='paired tonic bias, localized timing and speed-controlled inverse step',
            focus=['coactivation','impulse','extension','support'][k],knots=1+(j//2)%3,
            radius=[.22,.18,.27,.205][k],scale=[.118,.103,.159,.096][k],epochs=[56,62,66,58][k],
            shift=[-.022,0.,.033,.063,-.05][j%5],regularization=[.092,.32,.14,.65,.19,.038][j%6],
            stepsize=[1.,.72,1.1,.91][k],weights=[[.17,4.,.29,3.45,1.25,.42,.65],[.17,2.15,.24,5.5,.82,.4,.58],
            [.14,4.2,.31,2.9,1.34,.82,1.1],[.15,2.7,.32,4.1,1.21,.51,1.52]][k],
            importance=[1.52,2.7,1.04,1.8][k],transfer_effort=[.95,1.3,.71,1.84][k])
    return c
def validate_tone(c):
    active.validate_stance(dict(c,groups=LABELS))
    assert c['stage2']==sha('src/tone_study.py') and c['survey']==sha('src/tonus.py') and c['framework']==sha('src/anchor_study.py')
    assert c['ancestor'] is None and c['groups']==LABELS_TONE and len(LABELS)==len(LABELS_TONE)==28
    assert c['population']==40 and .03<=c['regularization']<=1 and c['mode']=='bare' and c['trainable']=='human'
    assert abs(c['shift'])<.09 and 0<c['radius']<.32 and len(c['weights'])==7 and min(c['weights'])>0
def fit_tone(w,c,seq):
    data=[];phase=[];start=[]
    for t in seq:
        ps=cycles(t);ix=np.isfinite(ps).all(1)
        if not np.any(ix):continue
        data.append(t['obs'][ix]);phase.append(ps[ix]);start.append(t['obs'][:60])
    X=np.vstack(data);p=np.vstack(phase)
    a=features_early(w,X);prefix=features_early(w,np.vstack(start))
    assert len(X)>=129 and X.shape[1]==67
    y=np.zeros((len(p),15,2,13))
    for i,(m,g,mus) in enumerate(PAIRED):
        gate=ex.pulse(p,m+c['shift'],g*[.82,1.,1.23][c['knots']-1])
        for j,k in mus.items():y[:,i,:,j]=k*gate
    opposite=np.array([1.,-1.])
    for i,x in enumerate([np.clip(6.*X[:,65],-1.,1.),np.clip(2.6*X[:,66],-1.,1.)],13):
        u=x[:,None]*opposite*ex.pulse(p,.76,.24)
        y[:,i,:,0]=.48*u;y[:,i,:,1]=-.41*u
    reg=a.T@a/len(a)+np.eye(129)*.00027+c['regularization']*(prefix.T@prefix)/len(prefix)
    labels=y.reshape(len(a),-1)
    coeff=np.linalg.solve(reg,a.T@labels/len(a))
    beta=np.zeros((28,26,129))
    beta[:13,:,-1]=np.tile(np.diag(SCALE),(1,2))
    beta[13:]=coeff.T.reshape(15,26,129)
    rms=np.sqrt(np.mean((a@coeff-labels).reshape(len(a),15,26)**2,axis=(0,2)))
    assert np.isfinite(beta).all()
    return beta,dict(frames=len(X),phase_shift=c['shift'],rms=rms,labels=LABELS_TONE,raw_scale=SCALE)
def design_tone(rng,m,gen,mu,cov,top,d,c,M):
    assert m==40 and len(top)==len(LABELS_TONE)
    z=np.zeros((40,len(top)))
    if gen==0:
        z[1:14,:13]=np.diag(np.ones(13))*.48
        z[14:27,:13]=-z[1:14,:13]
        z[27:39,:13]=pairs()/SCALE*.56
        z[-1,[2,4,5,7,8,9,11]]=[.42,.43,-.29,.24,-.36,-.14,.18]
    else:
        z[:8]=[top,mu,top+.44*d,top+d,top+1.72*d,top-.53*d,top*.81,top*1.15]
        # Symmetric perturbations and local direction estimates always use the same training seeds.
        u=np.linalg.qr(rng.standard_normal((28,16)),mode='reduced')[0].T*np.sqrt(28)
        delta=(u@np.linalg.cholesky(cov).T)*np.array([.35,.7,1.,1.38]*4)[:,None]
        idx=rng.permutation(28)
        if gen%4==1:idx[:13]=np.arange(13,26)
        if gen%4==3:idx[:13]=np.arange(13)
        for j in range(13 if gen%4 in (1,3) else 4):
            delta[j]=0.
            delta[j,idx[j]]=(.33 if gen<13 else .145)*c['stepsize']*rng.uniform(.64,1.44)
        if gen%3==0:delta[-2:]=np.eye(28)[-2:]*.36
        z[8:24]=top+delta;z[24:]=top-delta
    return cohort.restrict(np.clip(z,-2.6,2.6),M,c['radius'])
def loss_tone(r,wave,c):
    if not r['ok']:return 88.+22.*(1.-r['steps']/r['limit'])+9.*int(r['clearance']< -1.e-8)
    a=np.array(r['side'])/P['tol'];errors=.54*a.mean(0)+.46*a.max(0)
    y=wave[:808].reshape(2,4,101)
    def norm(signal):return np.sqrt(np.mean(signal**2,axis=1)).max()
    point=norm(y[:,3,[0,1,2,3,98,99,100]])
    support=norm(y[:,3,48:61])
    knee=norm(y[:,1,5:44])
    q=r['release']
    release=(1.4*q['toe_risk']+.47*q['collision']+.76*q['scrape']) if q else 7.
    z=np.minimum(errors,11.)-.63*np.minimum(errors,1.)
    direction=abs(r['drift']);speed=abs(r['speed']-.9)
    bound=6.8*max(0.,direction-.14-.013*r['steps']/HZ)+1.35*direction+9.*speed+57.*max(0.,speed-.05)
    value=z@c['weights']+c['importance']*.19*point+c['transfer_effort']*.5*support+.86*knee+bound+release
    value+=5.35*min(3.,r['repeated'])+19.*max(0.,.022-r['clearance'])
    return float(min(82.,value))
def linear_step(z,pairs,c):
    n=len(pairs)//len(z);assert n*len(z)==len(pairs) and len(z)==40
    valid=[all(t['ok'] for t,_ in pairs[i*n:i*n+n]) for i in range(len(z))]
    yes=[i for i in range(8,24) if valid[i] and valid[i+16]]
    if len(yes)<3 or not valid[0]:return None,len(yes),0.
    ids=np.r_[0,yes,np.array(yes)+16]
    raw=np.array([[pairs[i*n+j][1] for j in range(n)] for i in ids])
    v=cohort.wf.residual(raw,c['weights'])
    # Enforce preservation of speed and frontal stability during the waveform fit.
    v[...,-2:]=raw[...,-2:]*[5.4,2.54]
    v=v.reshape(len(ids),-1)/np.sqrt(n)
    m=len(yes);ref=v[0];a=v[1:m+1];b=v[m+1:]
    deriv=(a-b)*.5
    reg=.33*np.sum((a+b-2*ref)**2,axis=1)+.038*np.sum(deriv**2,axis=1)+.017
    lhs=deriv@deriv.T+np.diag(reg)
    alpha=np.linalg.solve(lhs,deriv@ref)
    step=-alpha@((z[yes]-z[np.array(yes)+16])*.5)
    g=min(1.,.75/(np.linalg.norm(step)+1.e-9))
    return g*step,len(yes),float(np.linalg.norm(ref)-np.linalg.norm(ref-g*alpha@deriv))
def evolve_tone(z,data,mu,cov,pc,c,it):
    n=len(data)//len(z)
    cost=np.array([cohort.grade(data[k*n:(k+1)*n],c) for k in range(len(z))])+.013*np.linalg.norm(z,axis=1)
    order=np.argsort(cost,kind='stable');j=int(order[0]);ix=order[:7]
    w=np.log(7.5/np.arange(1,8));w/=w.sum()
    if not it:
        new=z[j].copy();grad=z[j]*.15;num=0;gain=0.
    else:
        elite=w@z[ix];directions=z[ix]-z[0];pc=.57*pc+1.19*(elite-z[0])
        cov=.82*cov+.131*(directions.T@(w[:,None]*directions))+.049*np.outer(pc,pc)
        e,Q=np.linalg.eigh(cov)
        lower=.015+.039*(1.-min(1.,it/c['epochs']))
        cov=(Q*np.clip(e,lower**2,.32**2))@Q.T
        new=.18*mu+.82*elite
        grad,num,gain=linear_step(z,data,c)
        if grad is None or gain<=.002:grad=elite-z[0]
        else:grad=.88*grad+.12*(elite-z[0])
    return new,cov,pc,z[j],grad,dict(likelihood=cost,idx=j,spread=np.sqrt(np.diag(cov)),improvement=float(cost[0]-cost[j]),pairs=num,linear_estimate=gain)
def rank_tone(data,c,count):
    raw=active.rank(data,c,count)
    usable=[r for r,v in data[:count] if r['ok']]
    return dict(raw,eligible=len(usable),loss=float(raw['shape']+.033*np.mean([loss_tone(r,y,c) for r,y in data[count:]]) if len(data)>count else raw['shape']))
def select_tone(rows,c):
    base=rows[0]
    def value(t):
        return t['loss']+.87*t['hard']+.56*(10-t['safe'])+.21*(8-t['recovery'])
    allowed=[i for i,r in enumerate(rows) if r['eligible']>=base['eligible']-1 and r['hard']<=base['hard']+1 and r['safe']>=base['safe']-2]
    return min(allowed,key=lambda i:value(rows[i]))
@contextmanager
def install_tone():
    # The supervisor owns its search process exclusively. Restore original routines even on a failed job.
    changes=[(cohort,'loss_one',loss_tone),(previous_search,'validate_branch',validate_tone),(previous_search,'fit_branch',fit_tone),
       (previous_search,'sample',design_tone),(previous_search,'rank_branch',rank_tone),(previous_search,'select_branch',select_tone),(active,'evolve',evolve_tone)]
    before=[(m,k,getattr(m,k)) for m,k,v in changes]
    try:
        for mod,k,v in changes:setattr(mod,k,v)
        yield
    finally:
        for mod,k,v in before:setattr(mod,k,v)
def search_tone(folder,path,c):
    validate_tone(c);check()
    with install_tone():return previous_search.refine_search(folder,path,c)
