"""Optimize measured human response directions with paired forward-model differences on the training bank."""
from response_dictionary import *
import response_dictionary as dictionary
import axis_study as previous_study
from axis_study import cohort,protection,load_loss
from types import SimpleNamespace
def pulse_plan(path,v,j,seed):
    c=previous_study.plan_axes(path,v,j,seed)
    k=j%4
    c.update(groups=NAMES,identification=sha('src/strike_probe.py'),dictionary=sha('src/response_dictionary.py'),pairing=sha('src/pulse_study.py'),
       focus=['impact','compliance','momentum','flexion'][k],population=40,epochs=[26,23,28,24][k],pulse_count=[6,5,7,6][k],
       radius=[.113,.138,.098,.18][k],scale=[.158,.23,.125,.19][k],regularization=[.45,.15,.98,.34,1.55,.72,.1][j%7],
       ridge=[.24,.14,.41,.18][k],knots=1+j%3,shape=[[1.25,.24,.65,.46],[1.85,.42,.22,.25],[.75,.31,.56,.52],[2.9,.75,.35,.28]][k],
       weights=[[.05,2.3,.17,3.9,.55,.38,.48],[.07,3.9,.15,2.75,.41,.3,.61],[.13,1.6,.2,4.,.75,.48,.84],[.2,4.9,.1,2.6,.34,.3,.29]][k])
    return c
def validate(c):
    protection.validate(c)
    assert c['mechanics']==sha('src/muscle_axis.py') and c['geometry']==sha('src/axis_basis.py') and c['operator']==sha('src/axis_study.py')
    assert len(c['shape'])==4 and min(c['shape'])>=0
    assert c['identification']==sha('src/strike_probe.py') and c['dictionary']==sha('src/response_dictionary.py') and c['pairing']==sha('src/pulse_study.py')
    assert c['groups']==NAMES and c['population']==40 and 4<=c['pulse_count']<=8 and c['ridge']>0 and c['knots'] in (1,2,3)
def exploratory(k):
    z=np.zeros((8,len(NAMES)))
    z[1,0]=.68;z[2,1]=.94;z[3,2]=.77
    z[4,[1,11,12,19]]=[.43,.27,.34,.5]
    z[5,[0,1,15,17]]=[.53,.25,.38,.33]
    z[6,[10,11,12,14,16]]=[.55,.42,.33,.18,.16]
    z[7,[11,13,15,19]]=[.25,.45,.35,.66]
    return z*(1. if k==0 else .58)
def sampling(rng,m,gen,mu,cov,top,delta,c,M):
    assert m==40 and len(mu)==len(NAMES)
    # Same training cases and state prefixes for both signs. Random orthogonal frame in the proposal metric.
    pairs=16;d=len(mu)
    a=np.linalg.qr(rng.standard_normal((d,pairs)),mode='reduced')[0].T*np.sqrt(d)
    shift=a@np.linalg.cholesky(cov).T
    shift*=np.array([1.,.46,1.45,.68]*4)[:,None]
    proposals=np.vstack([top,mu,top+.42*delta,top+delta,top+1.65*delta,top-.39*delta,.73*top+.27*mu,1.18*top])
    if gen==0:proposals=exploratory(0)
    elif gen%4==0:proposals[6:8]=top+exploratory(1)[rng.choice(7,2,replace=False)+1]
    elif gen%5==0:proposals[-1]=0.
    z=np.vstack([proposals,top+shift,top-shift])
    return cohort.restrict(np.clip(z,-2.15,2.15),M,c['radius'])
def inverse_pairs(z,pairs,c):
    n=len(pairs)//len(z);assert n*len(z)==len(pairs) and len(z)==40
    ok=[all(r['ok'] for r,v in pairs[j*n:(j+1)*n]) for j in range(len(z))]
    if not ok[0]:return None,0,0.
    ids=np.array([i for i in range(8,24) if ok[i] and ok[i+16]],int)
    if len(ids)<5:return None,len(ids),0.
    use=np.r_[0,ids,ids+16]
    vals=np.array([[pairs[i*n+j][1] for j in range(n)] for i in use])
    y=cohort.wf.residual(vals,c['weights'])
    # The time axis, event detector and scalar definition are the original ones. No best-shift fitting.
    signals=vals[:,:,:808].reshape(len(use),n,2,4,101)
    bins=[np.r_[96:101,:5],np.r_[43:53],np.r_[53:62],np.r_[6:16],np.r_[18:38]]
    coarse=np.stack([signals[:,:,:,j,ix].mean(-1)*a for j,a in [(1,.37),(3,.26)] for ix in bins],-1)
    y=np.concatenate([y,coarse.reshape(len(use),n,-1)],-1)
    y=y.reshape(len(use),-1)/np.sqrt(n)
    r=y[0]
    jac=(y[1:1+len(ids)]-y[1+len(ids):])*.5
    steps=(z[ids]-z[ids+16])*.5
    # Curvature of paired probes is an uncertainty estimate. Irregular contact switches get less weight.
    bend=.5*(y[1:1+len(ids)]+y[1+len(ids):])-r
    energy=np.sum(jac*jac,1)
    reg=np.diag(np.maximum(.0002,np.sum(bend*bend,1)*.65+c['ridge']*energy.mean()))
    coeff=np.linalg.solve(jac@jac.T+reg,jac@r)
    d=-coeff@steps
    frac=min(1.,.98/max(np.linalg.norm(d),1.e-9))
    gain=np.linalg.norm(r)-np.linalg.norm(r-frac*coeff@jac)
    assert np.isfinite(gain) and np.isfinite(d).all()
    return frac*d,len(ids),float(gain)
def adapt(z,pairs,mu,cov,path,c,gen):
    n=len(pairs)//len(z)
    costs=np.array([cohort.grade(pairs[i*n:(i+1)*n],c) for i in range(len(z))])+.009*np.linalg.norm(z,axis=1)
    order=np.argsort(costs,kind='stable');win=int(order[0]);ids=order[:8]
    w=np.log(8.5/np.arange(1,9));w/=w.sum()
    elite=w@z[ids];shift=elite-z[0]
    # Adapt the distribution in coefficient space. The network itself is always a single parent plus one fitted correction.
    pc=.63*path+1.09*shift
    offsets=z[ids]-z[0]
    A=.78*cov+.154*offsets.T@(w[:,None]*offsets)+.066*np.outer(pc,pc)
    lo=max(.027,c['scale']*(.94**gen)*.47)
    eig,V=np.linalg.eigh(A);matrix=(V*np.clip(eig,lo**2,.39**2))@V.T
    delta,num,gain=inverse_pairs(z,pairs,c)
    # Local inverse is relative to the center. Test its displacement from the new incumbent.
    if delta is None or gain<=.001:delta=shift
    else:delta=.74*delta+.26*shift
    details=dict(likelihood=costs.tolist(),idx=win,spread=np.sqrt(np.diag(matrix)),improvement=float(costs[0]-costs[win]),pairs=num,linear_estimate=gain)
    return .18*mu+.82*elite,matrix,pc,z[win],delta,details
def configure_pulses():
    protection.install_guarded()
    cohort.CHANNELS=NAMES
    cohort.tb=SimpleNamespace(actor=dictionary.apply)
    cohort.loss_one=load_loss;cohort.population=sampling;cohort.adapt_population=adapt;cohort.rules=validate
    assert cohort.wf.packet is checked_packet
def study_pulses(folder,path,c):
    validate(c);check()
    assert H in ('A','B') and sha(path)==c['parent']
    dest=folder/'search';dest.mkdir(exist_ok=True)
    build=c['normal'][:16]
    assert not set(build)&set(c['normal'][-20:]+c['hard'])
    y=measure_family(path,build,c['pulse_count'],dest,c['workers'])
    cohort.fit_transfer=partial(dictionary.basis,pulse=y,guard=c['regularization'])
    return cohort.transfer_search(folder,path,c)
