"""Fit only human action feedback on paired, legal training starts.

A local model is fitted to changes versus the SAME actor at the SAME four
starts. The two linear constraints concern the observed knee and force
errors in the two free walks. Feasibility is checked again in simulation.
"""
from host_gate import require_worker
require_worker()
import joint_response as trial
from joint_response import *
from matched_progress import agreement,select

def constrained(H,b,C):
    """Minimize 0.5 u'Hu-b'u subject to C u <= 0. Two rows, H positive definite."""
    assert H.shape==(len(b),len(b)) and C.shape==(2,len(b))
    assert np.isfinite(H).all() and np.isfinite(b).all() and np.isfinite(C).all()
    weighted=np.linalg.solve(H,np.column_stack((b,C.T)))
    freely=weighted[:,0];X=weighted[:,1:]
    def feasible(x):return (C@x<=1.e-10).all()
    if feasible(freely):return freely
    candidates=[np.zeros_like(freely)]
    gram=C@X;offs=C@freely
    for rows in [[0],[1],[0,1]]:
        G=gram[np.ix_(rows,rows)]
        if not np.any(G):continue
        y=np.linalg.lstsq(G,offs[rows],rcond=1.e-11)[0]
        v=freely-X[:,rows]@y
        if feasible(v):candidates.append(v)
    return min(candidates,key=lambda x:float(x@(.5*H@x-b)))

def reweight(x,factor,knee):
    # Use the simultaneous two-foot quantities in their original order.
    # Replacing the pair by sum and difference is an isometry at factor = 1.
    x=np.array(x,dtype=float,copy=True)
    assert x.shape[-1]==1134 and np.isfinite(x).all() and factor>=1 and knee>=1
    original=x.shape
    y=x.reshape(-1,1134)
    a=y[:,:514].reshape(-1,2,257)[:,:,8:].reshape(-1,2,3,83)
    b=y[:,514:].reshape(-1,2,310)
    def rotate(f,g):
        u=(f+g)/np.sqrt(2.);v=(f-g)*(factor/np.sqrt(2.))
        f[...]=u;g[...]=v
    rotate(a[...,:24:2],a[...,1:24:2])
    rotate(b[...,:72].reshape(-1,2,2,2,18)[:,:,:,0],b[...,:72].reshape(-1,2,2,2,18)[:,:,:,1])
    a[...,36:60]*=knee
    b[...,72:144]*=knee
    return y.reshape(original)

def observed(t):
    m=t['real']
    assert m['n']==m['valid']==2 and t['residual'] is not None
    return (np.asarray(m['median'])/P['tol'])[[1,3]]

def fit(x,tests,kind):
    # Central differences, plus one-sided information when one side loses a step.
    # Penalize nonlinearity at the center before extrapolating.
    assert len(tests)==24
    if x['residual'] is None:return None
    moves=[];diff=[];change=[];curve=[]
    for k in range(12):
        a,b=tests[k],tests[k+12]
        valid=[t for t in (a,b) if t['residual'] is not None]
        if not valid:continue
        left=valid[0];right=valid[1] if len(valid)==2 else x
        w=1./len(valid)
        moves.append(w*(left['coeff']-right['coeff']))
        diff.append(w*(left['residual']-right['residual']))
        change.append(w*(observed(left)-observed(right)))
        curve.append(.5*(left['residual']+right['residual'])-x['residual'] if len(valid)==2 else diff[-1])
    if len(diff)<4:return None
    m=np.array(moves);E=np.stack(diff);K=np.stack(change).T
    policies=[]
    for focus in (1.,kind['exchange']):
        for knee in (1.,kind['flexion']):
            J=reweight(E,focus,knee);r=reweight(x['residual'],focus,knee)
            bias=reweight(curve,focus,knee)
            G=J@J.T
            H=G+np.diag(.03+.11*np.diag(G)+.27*(bias*bias).sum(1)+.015*(m*m).sum(1))
            # Give the two measured errors explicit weight in addition to fitting the curves.
            b=-J@r-kind['progress']*(K.T@np.array([3.,1.]))
            sol=constrained(H,b,K)
            move=sol@m
            shrink=min(1.,2.05/(np.linalg.norm(move)+1.e-12))
            assert (K@sol<=1.e-9).all()
            policies.extend([w*shrink*move for w in (.71,1.46)])
    return np.stack(policies)

def bound(origin,proposed,M,radius):
    # Scale along the fitted ray so neither clipping nor radial projection
    # rotates a feasible update away from its predicted direction.
    assert np.abs(origin).max()<=3.+1.e-10 and origin@M@origin<=radius**2+1.e-9
    def okay(t):
        z=origin+proposed*t[:,None]
        return (np.abs(z).max(1)<=3.) & (np.einsum('ni,ij,nj->n',z,M,z)<=radius**2)
    hi=np.ones(len(proposed));lo=okay(hi).astype(float)
    for _ in range(29):
        mid=(hi+lo)/2.;ok=okay(mid)
        lo=np.where(ok,mid,lo);hi=np.where(ok,hi,mid)
    return origin+lo[:,None]*proposed

def choose(x,tests):
    ranks=[(0.,-1)]
    for j,row in enumerate(tests):
        if row['residual'] is None or row['value']>=x['value']:continue
        a=x['real'];b=row['real']
        if b['safe']<a['safe'] or b['hard']>a['hard']:continue
        gain=x['value']-row['value']
        if x['residual'] is not None:
            q=observed(x)-observed(row)
            if min(q)<0.:continue
            gain+=19.*min(q)+4.*q[0]+q[1]
        ranks.append((float(gain),j))
    return max(ranks)[1]

def step_search(take,elite,rng,g,M,vel,scale,c):
    u=vary(rng,g,scale,elite['coeff'],vel,M,c)
    rows=take('plus',np.clip(u,-3.,3.) if np.abs(u).max()<=3. else bound(elite['coeff'],u-elite['coeff'],M,c['radius']))
    v=fit(elite,rows,c['paired'])
    fallback=v is None
    if fallback:
        v=rng.normal(0.,scale*.45,(8,DIM))
    # Identical and near-zero predictions get a fresh, recorded local probe.
    z=bound(elite['coeff'],v,M,c['radius'])
    replaced=[]
    for j in range(len(z)):
        if np.linalg.norm(z[j]-elite['coeff'])<1.e-7 or any(np.linalg.norm(t-z[j])<1.e-7 for t in z[:j]):
            z[j]=bound(elite['coeff'],rng.normal(0.,scale*.32,(1,DIM))-.08*elite['coeff'],M,c['radius'])[0]
            replaced.append(j)
    tests=rows+take('fit',z)
    j=choose(elite,tests);best=tests[j] if j>=0 else elite
    vel=.63*vel+.72*(best['coeff']-elite['coeff'])
    scale*=.833 if j<0 else (1.065 if j<24 else .989)
    cost=dict(applied=j,valid=sum(p['residual'] is not None for p in tests),start=elite['value'],best=best['value'],
              support=best['real'],landing=best['hit'],scores=[p['value'] for p in tests],scale=scale,fallback=fallback,
              replaced=replaced,initial=elite['real'])
    return best,vel,float(np.clip(scale,.009,.15)),cost

def inner(pool,dest,c,w,beta,M,anchors,control,ref,beat):
    rng=np.random.default_rng(c['seed'])
    zero=np.zeros(DIM);keep=[zero];carry=[zero];scores=[];choices=[]
    for j,(pair,ids) in enumerate(panels(anchors,control,rng,c['epochs']//c['window'])):
        def query(key,z):
            out,ns,n=evaluate_group(pool,key,z,pair,ids,w,beta,ref,c,dest)
            beat(ns,n,None)
            return out
        first=query(f'start-{j:02d}',carry)
        selected=1+choose(first[0],first[1:])
        elite=first[selected];scale=c['step'];velocity=zero
        for i in range(c['window']):
            check()
            k=j*c['window']+i
            elite,velocity,scale,record=step_search(lambda mode,z:query(f'{mode}-{k:03d}',z),elite,rng,i,M,velocity,scale,c)
            scores.append(record);beat(0,0,k+1)
        picks=unique([zero,elite['coeff']]+[x['coeff'] for x in sorted(first,key=lambda t:t['value'])[:3]])
        keep=unique(keep+picks);carry=picks
        choices.append(dict(batch=j,step=j*c['window'],starts=ids,branch=[v['i'] for v in pair],
            parent=first[0]['value'],selected=selected,entry=first[selected]['value'],exit=elite['value'],active=elite['residual'] is not None))
    return keep,scores,choices
