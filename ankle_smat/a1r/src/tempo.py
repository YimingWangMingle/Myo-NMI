"""A paired whole-stride search with correlated directions and a cadence regression check."""
from load_response import response_sweep,response_direction
from stride_search import *
from multiprocessing.reduction import ForkingPickler
def policy(w,beta,z,groups):
    # Rows allow coupled control of hip excursion, pre-landing knee moment and toe-off.
    z=z.reshape(beta.shape[-1],len(groups))
    change=np.zeros((13,129))
    basis=np.zeros((len(groups),13))
    for i,g in enumerate(groups):
        for j,gain in g:basis[i,j]=gain
    return project(w,beta,z@basis,list(range(13)))
def score(r,c):
    if not r['ok']:
        return 19.+14.*(1.-r['steps']/r['limit'])+5.*(r['clearance']< -1.e-8)
    ratios=np.minimum(np.asarray(r['err'])/P['tol'],10.)
    local,impulse,knee,push,locked,co=r['load']
    cost=ratios@np.array(c['weights'])
    # Charge large cadence and step regressions even if contact force is improving.
    shape=.15*local+.12*impulse+.15*push+.66*knee+.45*locked+.11*co
    fail=2*r['repeated']+1.2*r['unusual']+20*max(0.,abs(r['speed']-.9)-.05)+4*abs(r['speed']-.9)+.75*abs(r['drift'])+27*max(0.,.02-r['clearance'])
    return float(cost+shape+fail+.7*max(0.,ratios[4]-1.1)**2+.44*max(0.,ratios[5]-1.)**2)
def update(mean,cov,z,loss):
    # Weighted covariance of the entire parameter vector. Do not merge actor networks.
    ranked=np.argsort(loss)[:6];weights=np.log(6.5/np.arange(1,7));weights/=weights.sum()
    elite=z[ranked];u=weights@elite;d=elite-u
    nxt=.69*cov+.25*d.T@(weights[:,None]*d)+.06*np.outer(u-mean,u-mean)
    vals,q=np.linalg.eigh(nxt)
    return .2*mean+.8*u,(q*np.clip(vals,.025**2,.58**2))@q.T
def objective(group,c):
    errors=np.array([score(r,c) for r in group])
    return .80*errors.mean()+.2*np.quantile(errors,.8)
def safe_pick(candidates):
    b=candidates[0]
    ids=[j for j,r in enumerate(candidates) if r['safe']>=b['safe'] and r['recovery']>=b['recovery'] and r['hard']<=b['hard']]
    return min(ids,key=lambda j:candidates[j]['loss'])
def specification(path,v,j,seed):
    rng=np.random.default_rng(seed)
    sets=[[[2,1.],[3,.9],[9,-.45]],[[8,-1.35],[9,-.55]],[[7,1.],[6,-1.]],[[10,.85],[11,.95],[12,-1.35]],[[0,.25],[1,-.3]],[[2,.55],[6,.78],[8,-.5]]]
    if j%3==1:sets.extend([[[11,1.2],[10,-.4]],[[3,1.],[2,-.3]]])
    if j%3==2:sets.extend([[[4,.75],[5,-.5],[12,.85]],[[6,.65],[7,.4],[9,-.5]]])
    return dict(parent=sha(path),mode='bare',trainable='human',split='train',normal=[int(i) for i in rng.permutation(v['normal'])],
        hard=[int(i) for i in rng.permutation(v['hard'])],population=24,epochs=12+2*(j%3),replicas=4,horizon=260,
        groups=sets,seed=seed,knots=[6,8,7][j%3],workers=8,scale=[.27,.15,.35,.21][j%4],method='paired covariance',
        weights=[[.1,.6,.12,1.18,.7,.4,.25],[.09,.45,.13,.89,1.3,.55,.36],[.08,.8,.12,1.26,.5,.3,.18]][j%3],source=sha('src/tempo.py'))
def search(folder,path,c):
    check();assert H=='B' and c['parent']==sha(path) and c['source']==sha('src/tempo.py')
    assert c['split']=='train' and c['mode']=='bare' and c['trainable']=='human'
    legal=read(Q/'first.json');assert sorted(c['hard'])==sorted(legal['hard']) and sorted(c['normal']+c['hard'])==sorted(legal['legal'])
    out=folder/'search';out.mkdir(exist_ok=True)
    if (out/'summary.json').exists():
        x=read(out/'summary.json');assert x['spec']==c and x['proposal']==sha(out/'initial.npz');return
    start=time.time();cpu0=measure()[0]
    normal=c['normal'][:-8];checks=c['normal'][-8:]+c['hard'][:4];w=weights(path);rng=np.random.default_rng(c['seed'])
    ticks=0;sub=0
    def account(runs):
        nonlocal ticks,sub
        ticks+=sum(a['steps'] for a in runs);sub+=sum(a['nsub'] for a in runs)
    k=c['knots'];groups=c['groups'];count=k*len(groups);m=c['population'];n=c['replicas']
    center=np.zeros(count);cov=np.eye(count)*c['scale']**2;hist=[];proposals=[]
    with concurrent.futures.ProcessPoolExecutor(8,mp_context=multiprocessing.get_context('fork'),initializer=init_worker) as ex:
        train=list(ex.map(sweep,[(i,310,w,True) for i in normal[:8]]))
        account([x for x,_ in train]);sequences=[s for r,s in train if r['ok']]
        if not sequences:raise ArithmeticError('missing stable training cycles')
        beta,stats=response_direction(w,k,sequences);compressed(out/'directions.npz',beta=beta)
        def net(z):return policy(w,beta,z,groups)
        for it in range(c['epochs']):
            check();ids=[int(x) for x in rng.choice(normal,n,replace=False)]
            e=rng.standard_normal((m//2,count))@np.linalg.cholesky(cov).T
            z=np.clip(center+np.vstack([e,-e]),-1.65,1.65)
            z[0]=0;z[1]=center
            if proposals:z[2]=proposals[-1]
            f=out/f'rows-{it:02}.json';p=f.with_suffix('.npz')
            if f.exists() and p.exists():
                with np.load(p) as a:np.testing.assert_array_equal(z,a['z']);np.testing.assert_array_equal(ids,a['ids'])
                rows=read(f)
            else:
                rows=list(ex.map(response_sweep,[(i,c['horizon'],net(a),False) for a in z for i in ids]))
                compressed(p,z=z,ids=ids);put(f,rows)
            account(rows)
            loss=[objective(rows[j*n:(j+1)*n],c)+.13*np.mean(z[j]**2) for j in range(m)]
            center,cov=update(center,cov,z,loss)
            best=int(np.argmin(loss));proposals.append(z[best].copy())
            hist.append(dict(parent=loss[0],best=loss[best],winner=best,clean=sum(r['ok'] for r in rows),eigen=np.linalg.eigvalsh(cov)))
            put(LOG/'stride.json',dict(name=folder.name,epoch=it+1,epochs=c['epochs'],ticks=ticks,physical=sub,updated=time.time()))
        finalists=[np.zeros(count),center]
        for z in reversed(proposals):
            if len(finalists)>=8:break
            if not any(np.array_equal(z,t) for t in finalists):finalists.append(z)
        runs=list(ex.map(response_sweep,[(i,500,net(z),False) for z in finalists for i in checks]));account(runs)
        valid=[]
        for j,z in enumerate(finalists):
            tests=runs[j*len(checks):(j+1)*len(checks)]
            clean=tests[:8];tough=tests[8:]
            valid.append(dict(loss=objective(clean,c)+.16*objective(tough,c),safe=credible(clean),recovery=credible(tough),hard=sum(int(r['clearance']< -1.e-8) for r in tests),all=tests))
        idx=safe_pick(valid);winner=net(finalists[idx])
        compressed(out/'initial.npz',**{f'p{j}':a for j,a in enumerate(winner)})
        compressed(out/'finalists.npz',parameters=finalists)
        proof=list(ex.map(sweep,[(i,500,winner,str(out/'heldout'/f'{i:02}.npz')) for i in checks]));account(proof)
        for a,b in zip(proof,valid[idx]['all'],strict=True):assert all(a[x]==b[x] for x in ('clearance','speed','drift','steps','nsub'))
    put(out/'summary.json',dict(spec=c,parent=sha(path),proposal=sha(out/'initial.npz'),stats=stats,epochs=hist,selected=idx,
        validation=valid,checked=checks,control_steps=ticks,physical_steps=sub,cpu_s=measure()[0]-cpu0,wall=time.time()-start,code=sha('src/tempo.py'),ppo=False))
