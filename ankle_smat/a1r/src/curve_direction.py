"""Resolve the signed error over an entire stride while retaining the original two-start checks.

Only completed training trajectories are analyzed. No phase signal enters the network.
The block decomposition preserves squared error before weighting.
"""
from host_gate import require_worker
require_worker()
from paired_direction import *
import paired_direction as local
from gait import features as gait_features
import share_window as windows

BOUNDS=(0,3,6,12,20,30,38,46,52,58,66,76,86,94,98,101)
NB=len(BOUNDS)-1
TOL=np.array(P['tol'])[[1,3]]
def bands(data):
    # Orthogonal constant and fluctuation in each interval. Keep the sign of the constant.
    a=np.asarray(data,dtype=float)
    assert a.shape[-2:]==(2,101) and np.isfinite(a).all()
    u=np.add.reduceat(a,BOUNDS[:-1],axis=-1)/np.sqrt(np.diff(BOUNDS))
    e=np.add.reduceat(a*a,BOUNDS[:-1],axis=-1)
    q=np.stack((u,np.sqrt(np.maximum(0.,e-u*u))),-1)/np.sqrt(101.)
    assert np.allclose(np.sum(q*q,axis=(-1,-2)),np.mean(a*a,axis=-1),rtol=1.e-11,atol=1.e-11)
    return q

def packet(x):
    # Two free walks, both legs. An orthonormal transformation separates the
    # common error, left-right differences, differences across starts and their interaction.
    a=np.asarray(x,dtype=float)
    assert a.shape==(2,2,2,NB,2) and np.isfinite(a).all()
    a=a/TOL[None,None,:,None,None]
    rot=.5*np.array([[1.,1.,1.,1.],[1.,-1.,1.,-1.],[1.,1.,-1.,-1.],[1.,-1.,-1.,1.]])
    out=(rot@a.reshape(4,-1)).reshape(4,2,NB,2)
    assert np.isclose(np.sum(a*a),np.sum(out*out),rtol=1.e-12)
    return out/2.

def scaled(x,gain,knee):
    y=np.asarray(x,dtype=float)
    assert y.shape[-1]==1134+4*2*NB*2 and gain>=1. and knee>=1.
    head=local.reweight(y[...,:1134],2.,2.)
    a=y[...,1134:].copy().reshape(-1,4,2,NB,2)
    a[:,0,:,:,0]*=gain
    a[:,:,0]*=knee
    return np.concatenate([head,a.reshape(*y.shape[:-1],-1)],axis=-1)

def sample(job):
    # Exactly the same autonomous trajectory as contact_grid.sample. The extra
    # descriptor uses the existing position and force arrays, with no further simulation.
    i,n,w=job
    assert i in read('queue/stride.json')['legal'] and n>=210
    r,d=serialize_sweep((i,n,w,True))
    if not r['ok']:return r,None
    assert r['split']=='train' and sim().suit is None and r['hash']==arr(bank('train')['state'][i])
    q=np.asarray(d['qpos'])
    a=np.degrees(q[:,[6,11,12,23,28,29]].reshape(-1,2,3))*[1.,-1.,1.]
    t=100 if n>=500 else 50
    u,j,_,_=windows.windows(d['force'],a,sim().mg,(t,n))
    if set(j)!={0,1}:return dict(r,ok=False,detail='no complete exchanges on one or both sides'),None
    avg=np.stack([u[j==k].mean(0) for k in [0,1]])
    stats=windows.metrics(u)
    mid=np.stack([stats[j==k].mean(0) for k in [0,1]])
    end=min(n//2,134)
    speed=(q[-1,0]-q[-end-1,0])*HZ/end
    drift=(q[-1,2]-q[-end-1,2])*HZ/end
    assert np.isfinite(np.r_[avg.ravel(),mid.ravel(),speed,drift]).all()
    # Leg length only enters step-length scalars. Retain those scalars from the first evaluator.
    angles=gait_features(a,d['force'],np.asarray(d['heel']),np.ones(2),sim().mg/9.81,(t/HZ,n/HZ))
    err=(angles['curves']-desired()['curves'])[:,[1,3]]
    h=bands(err)
    assert np.allclose(np.sqrt(np.sum(h*h,axis=(-1,-2))),np.asarray(r['side'])[:,[1,3]],atol=1.e-8,rtol=1.e-9)
    r.update(sharing=mid,pairs=[int((j==k).sum()) for k in [0,1]],end_speed=speed,end_drift=drift)
    return r,(avg,h)

def evaluate_group(pool,name,z,points,ordinary,w,beta,ref,c,dest):
    assert len(points)==len(ordinary)==2 and len({d['i'] for d in points}|set(ordinary))==4
    assert all(d['admitted'] and d['split']=='train' and d['legal']==arr(bank('train')['state'][d['i']]) for d in points)
    assert len({d['side'] for d in points})==2
    ids=[d['i'] for d in points]+list(ordinary)
    assert set(ids)<=set(c['normal'][:-20])
    assert hashlib.sha256(np.ascontiguousarray(ref).tobytes()).hexdigest()==c['target']
    data=dest/(name+'.npz');record=data.with_suffix('.json');z=np.stack(z)
    spec=dict(plan=hashlib.sha256(jsonstr(c).encode()).hexdigest(),directions=arr(beta),params=arr(z),ids=ids,
        state=[arr(d['snapshot'][0]) for d in points])
    if record.exists():
        t=read(record)
        assert t['spec']==spec and t['raw']==sha(data)
        with np.load(data) as p:
            branch=p['native'];roll=p['exchange'];waves=p['bands'];np.testing.assert_array_equal(z,p['coeff'])
        rows=t['rows']
    else:
        values=[apply(w,beta,v) for v in z]
        queue=[]
        for model in values:
            queue.extend([pool.submit(match,(d,model,ref,112)) for d in points])
            queue.extend([pool.submit(sample,(i,c['frames'],model)) for i in ordinary])
        packets=[job.result() for job in queue]
        rows=[r for r,x in packets]
        branch=[x if x is not None else np.zeros(257) for i,(r,x) in enumerate(packets) if i%4<2]
        roll=[x[0] if x is not None else np.zeros((2,9,18)) for i,(r,x) in enumerate(packets) if i%4>=2]
        waves=[x[1] if x is not None else np.zeros((2,2,NB,2)) for i,(r,x) in enumerate(packets) if i%4>=2]
        compressed(data,native=branch,exchange=roll,coeff=z,bands=waves)
        put(record,dict(spec=spec,raw=sha(data),rows=rows))
    results=[];ns=ctl=0
    for k,coef in enumerate(z):
        q=rows[k*4:k*4+4];assert [s['i'] for s in q]==ids
        for j,s in enumerate(q):
            assert s['hash']==arr(bank('train')['state'][s['i']])
            ns+=s['sub' if j<2 else 'nsub'];ctl+=s['ticks' if j<2 else 'steps']
        g=[(r,branch[2*k+j] if r['valid'] else None) for j,r in enumerate(q[:2])]
        g.extend([(r,roll[2*k+j] if r['ok'] else None) for j,r in enumerate(q[2:])])
        loss,error=joint_error(g,c)
        if error is not None:
            more=packet(waves[2*k:2*k+2])
            q=np.asarray([r['side'] for r,_ in g[2:]])[:,:,[1,3]]/TOL
            assert np.allclose(np.sum(more*more,axis=(0,2,3)),np.mean(q*q,axis=(0,1)),atol=1.e-8)
            error=np.r_[error,more.ravel()]
        results.append(dict(value=loss,residual=error,coeff=coef,real=summarize(g[2:]),hit=probe_energy(k,g[:2])))
    return results,ns,ctl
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
    for focus in (1.,kind['gain']):
        for knee in (1.,kind['flexion']):
            J=scaled(E,focus,knee);r=scaled(x['residual'],focus,knee)
            bias=scaled(curve,focus,knee)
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

def step_search(take,elite,rng,g,M,vel,scale,c):
    u=vary(rng,g,scale,elite['coeff'],vel,M,c)
    rows=take('plus',np.clip(u,-3.,3.) if np.abs(u).max()<=3. else bound(elite['coeff'],u-elite['coeff'],M,c['radius']))
    v=fit(elite,rows,c['curves'])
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
