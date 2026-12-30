"""Distribution search for the transfer of load, using independent training cases and a single human policy."""
import transfer_basis as tb
from transfer_basis import *
from load_response import _original_sweep
def transfer_plan(path,v,j,seed):
    c=tempo.specification(path,v,j,seed)
    variant=j%4
    c.update(source=sha('src/transfer_fit.py'),basis=sha('src/transfer_basis.py'),method='delayed support and transfer',groups=CHANNELS,
        knots=[2,1,3][j%3],population=24,epochs=[32,40,36,44][variant],replicas=2,scale=[.24,.17,.32,.21][(j//2)%4],
        radius=[.19,.155,.22,.14][j%4],focus=['transfer','flexion','trailing','cadence'][variant],
        weights=[[.1,1.7,.15,2.6,.5,.18,.4],[.1,4.1,.18,1.8,.45,.18,.36],[.1,1.45,.16,3.2,.55,.2,.55],[.14,2.,.12,2.,1.34,.3,.8]][variant],
        guard='recovery' if H=='A' else 'shape',timing=[.93,.97,.96,.94][variant])
    return c
def loss_one(row,wave,c):
    # Optimize the unshifted load transfer while guarding speed and bilateral gait.
    if not row['ok']:return 36.+8.*int(row['clearance']< -1e-8)+14.*(1-row['steps']/row['limit'])
    both=np.array(row['side'])/P['tol'];a=np.max(both,axis=0);b=both.mean(0)
    r=.6*b+.4*a
    r-=.45*np.minimum(1.,r)
    y=wave[:808].reshape(2,4,101)
    strike=np.r_[:6,94:101]
    onset=np.sqrt(np.mean(y[:,3,strike]**2))
    unloading=np.sqrt(np.mean(y[:,3,41:63]**2))
    shape=np.sqrt(np.mean(y[:,1,4:43]**2))
    fast=abs(row['speed']-.9)
    limits=24*max(0,.02-row['clearance'])+32*max(0.,fast-.061)+1.8*fast+3.*row['repeated']
    return float(np.array(c['weights'])@np.minimum(10,r)+.15*onset+(.68 if c['focus']=='trailing' else .29)*unloading+
                 .46*shape+limits+.85*abs(row['drift'])+1.4*max(0.,abs(row['drift'])-.35))
def grade(rows,c):
    result=np.array([loss_one(r,v,c) for r,v in rows])
    return .86*result.mean()+.14*np.max(result)
def population(rng,m,gen,mu,cov,top,delta,c,M):
    dim=len(mu);n=m//2
    dx=rng.standard_normal((n,dim))@np.linalg.cholesky(cov).T
    z=mu+np.vstack([dx,-dx])
    z[0]=top;z[1]=mu
    if gen==0:
        # Fixed, training-only signed probes that showed a difference in the offset of the force curve.
        z[:8]=0.;z[1,6]=.65;z[2,0]=.65;z[3,3]=.65;z[4,9]=-.65
        z[5,[6,3]]=[.46,.26];z[6,[6,5,0]]=[.44,.23,.34];z[7,11]=.52
    else:
        for j,mul in enumerate([.45,1.,1.65],2):z[j]=top+delta*mul
        z[5]=mu*.63+.37*top
        if gen%5==0:z[5]=0.
    z=restrict(np.clip(z,-2.15,2.15),M,c['radius'])
    # Keep the shape of the sampling batch but never integrate duplicate proposals for the same state.
    return z
def adapt_population(z,pairs,mu,cov,path,c,gen):
    m=len(z);n=len(pairs)//m;dim=z.shape[1]
    costs=np.asarray([grade(pairs[i*n:(i+1)*n],c) for i in range(m)])+.006*np.linalg.norm(z,axis=1)
    order=np.argsort(costs,kind='stable');win=int(order[0])
    top=order[:6];weights=np.log(6.5/np.arange(1,7));weights/=weights.sum()
    mnext=weights@z[top];d=z[top]-mu;step=mnext-mu
    # Correlated updates to the phase coefficients, no averaging of network parameters.
    path=.68*path+1.24*step
    covnew=.82*cov+.125*d.T@(weights[:,None]*d)+.055*np.outer(path,path)
    eig,axes=np.linalg.eigh(covnew)
    std=max(.03,c['scale']*(c['timing']**gen)*.6)
    cov=(axes*np.clip(eig,std**2,.50**2))@axes.T
    mu=.25*mu+.75*mnext
    # Local waveform fit is supplementary to the direct population ranking.
    delta=[]
    for j in range(n):
        valid=[i for i in order if pairs[n*i+j][0]['ok']]
        if len(valid)<6 or valid[0]!=win:continue
        u=wf.residual(np.stack([pairs[n*i+j][1] for i in valid]),c['weights'])
        change,improve=wf.inverse_fit(z[valid],u,.18,.53)
        if improve>0:delta.append(change)
    d=np.mean(delta,axis=0) if delta else step
    return mu,cov,path,z[win],d,dict(likelihood=costs.tolist(),idx=win,spread=np.sqrt(np.diag(cov)),improvement=float(costs[0]-costs[win]))
def ranked(rows,c,count):
    primary=rows[:count];difficult=rows[count:]
    def steady(r):return r['ok'] and .78<=r['speed']<=1.02 and abs(r['drift'])<=.58 and not r['repeated']
    hard=sum(r['clearance']< -1.e-8 for r,y in rows)
    safe=sum(steady(r) for r,y in primary);recovery=sum(steady(r) for r,y in difficult)
    loss=grade(primary,c)
    dh=np.mean([loss_one(r,v,c) for r,v in difficult]) if difficult else 0.
    return dict(safe=int(safe),recovery=int(recovery),hard=int(hard),loss=float(loss+.12*dh),shape=loss,all=[r for r,v in rows])
def select_index(valid,c):
    q=valid[0]
    def delta(r):
        a,b,h=max(0,q['safe']-r['safe']),max(0,q['recovery']-r['recovery']),max(0,r['hard']-q['hard'])
        return r['loss']+1.2*a+.42*b+1.15*h
    # These two arms differ only in how training trajectories are prioritized for PPO initialization.
    # Both face the exact same full 24-episode evaluation afterwards.
    if c['guard']=='recovery':
        pool=[i for i,v in enumerate(valid) if v['hard']<=q['hard'] and v['safe']>=q['safe'] and v['recovery']>=q['recovery']]
    else:pool=range(len(valid))
    return min(pool,key=lambda i:delta(valid[i]))
def rules(c):
    assert c['method']=='delayed support and transfer' and c['source']==sha('src/transfer_fit.py') and c['basis']==sha('src/transfer_basis.py')
    assert c['groups']==CHANNELS and c['workers']==8 and c['mode']=='bare' and c['split']=='train' and c['trainable']=='human'
    v=read('queue/stride.json')
    assert sorted(c['normal'])==sorted(v['normal']) and sorted(c['hard'])==sorted(v['hard'])
    assert sorted(c['normal']+c['hard'])==sorted(v['legal']) and len(set(v['legal']))==89
def transfer_search(folder,path,c):
    rules(c);check()
    assert c['parent']==sha(path) and H in ('A','B')
    dest=folder/'search';dest.mkdir(exist_ok=True)
    if (dest/'summary.json').exists():
        old=read(dest/'summary.json');assert old['spec']==c and old['proposal']==sha(dest/'initial.npz');return
    w=weights(path);rng=np.random.default_rng(c['seed'])
    start=time.time();cpu=measure()[0]
    nsub=ticks=0
    def account(items):
        nonlocal nsub,ticks
        nsub+=sum(r['nsub'] for r,y in items);ticks+=sum(r['steps'] for r,y in items)
    def progress(k):
        put(LOG/'stride.json',dict(name=folder.name,epoch=k,epochs=c['epochs']+2,ticks=ticks,physical=nsub,updated=time.time()))
    build=c['normal'][:-20];screen=c['normal'][-20:-10]+c['hard'][:4];held=c['normal'][-10:]+c['hard'][4:]
    assert len(set(build+screen+held))==89
    with concurrent.futures.ProcessPoolExecutor(8,mp_context=multiprocessing.get_context('fork'),initializer=init_worker) as pool:
        samples=list(pool.map(_original_sweep,[(i,350,w,True) for i in build[:12]]));account(samples)
        seq=[u for r,u in samples if r['ok']]
        beta,fit=fit_transfer(w,c['knots'],seq)
        def net(coeff):return tb.actor(w,beta,coeff)
        dim=len(CHANNELS)
        mat=sensitivity(w,np.vstack([d['obs'][::3] for d in seq]),net,dim)
        assert np.linalg.eigvalsh(mat).min()>0
        compressed(dest/'directions.npz',beta=beta,metric=mat)
        def collect(tag,z,indices,t):
            check()
            cache=dest/(tag+'.npz');report=cache.with_suffix('.json');seal=cache.with_suffix('.complete')
            a,inv=np.unique(z,axis=0,return_inverse=True);inv=inv.ravel();num=len(indices)
            if seal.exists():
                summary=read(seal)
                assert sha(cache)==summary['archive'] and sha(report)==summary['rows']
                with np.load(cache) as f:
                    for key,value in [('input',z),('coeff',a),('ids',indices),('basis',beta)]:np.testing.assert_array_equal(f[key],value)
                    raw=f['wave']
                data=[(r,u if r['ok'] else None) for r,u in zip(read(report),raw,strict=True)]
            else:
                data=list(pool.map(wf.packet,[(i,t,net(x)) for x in a for i in indices]))
                compressed(cache,input=z,coeff=a,ids=indices,basis=beta,wave=np.stack([v if r['ok'] else np.zeros(816) for r,v in data]))
                put(report,[r for r,v in data]);put(seal,dict(archive=sha(cache),rows=sha(report)))
            assert len(data)==len(a)*num and all(r['split']=='train' and r['i']==indices[j%num] and r['limit']==t for j,(r,v) in enumerate(data))
            account(data)
            return [data[k*num+l] for k in inv for l in range(num)]
        mu=np.zeros(dim);top=mu.copy();d=mu.copy();pc=mu.copy()
        cov=np.eye(dim)*c['scale']**2
        hist=[];archive=[]
        for it in range(c['epochs']):
            z=population(rng,c['population'],it,mu,cov,top,d,c,mat)
            tail=it>=.62*c['epochs']
            ids=[int(i) for i in rng.choice(build,3 if tail else 2,replace=False)]
            data=collect(f'epoch-{it:03}',z,ids,305 if tail else 245)
            mu,cov,pc,top,d,diag=adapt_population(z,data,mu,cov,pc,c,it)
            hist.append(dict(episode=ids,first=diag['likelihood'][0],winner=diag['likelihood'][diag['idx']], **diag))
            if np.linalg.norm(top)>1.e-8:archive.append((hist[-1]['winner'],top.copy()))
            progress(it+1)
        finalists=[np.zeros(dim)]
        for x in [top,restrict(mu[None,:],mat,c['radius'])[0]]+[a for _,a in sorted(archive,key=lambda u:u[0])]:
            if len(finalists)==10:break
            if min(np.linalg.norm(x-y) for y in finalists)>.025:finalists.append(x)
        if len(finalists)<2:finalists.extend(population(rng,24,0,mu,cov,top,d,c,mat)[1:5])
        probe=collect('probe',np.array(finalists),screen,500);u=len(screen)
        first=[ranked(probe[j:j+u],c,10) for j in range(0,len(probe),u)]
        best=sorted(range(1,len(first)),key=lambda i:first[i]['loss']+.48*first[i]['hard']+.55*(10-first[i]['safe']))[:3]
        candidates=[np.zeros(dim)]
        for i in best:candidates.extend(finalists[i]*a for a in [1.,.62,.28])
        progress(c['epochs']+1)
        data=collect('validation',np.array(candidates),held,810);u=len(held)
        valid=[ranked(data[j:j+u],c,10) for j in range(0,len(data),u)]
        idx=select_index(valid,c);actor0=net(candidates[idx])
        compressed(dest/'initial.npz',**{f'p{j}':a for j,a in enumerate(actor0)})
        proof=list(pool.map(_original_sweep,[(i,810,actor0,str(dest/'heldout'/f'{i:02}.npz')) for i in held]));account([(r,None) for r in proof])
        for r,v in zip(proof,valid[idx]['all'],strict=True):
            assert all(r[g]==v[g] for g in ('i','speed','drift','clearance','nsub','ok'))
        progress(c['epochs']+2)
    put(dest/'summary.json',dict(parent=c['parent'],spec=c,proposal=sha(dest/'initial.npz'),stats=fit,epochs=hist,preliminary=first,probe=screen,
       checked=held,validation=valid,selected=int(idx),physical_steps=nsub,control_steps=ticks,cpu_s=measure()[0]-cpu,wall=time.time()-start,code=c['source'],ppo=False))
