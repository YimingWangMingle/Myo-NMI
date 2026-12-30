"""Gait optimization around a safety-qualified or low-impact human parent, bounded by long training checks."""
from wave_fit import *
import wave_fit as wf
from load_response import _original_sweep
def spec_for(path,v,j,seed):
    x=wf.proposal_config(path,v,j,seed)
    # Coupled hip and knee extension, dorsiflexion and trailing-leg push-off.
    basis=[[[8,-1.7],[9,-.9],[7,.75]],[[2,1.1],[3,.68],[6,-.72]],[[11,1.],[10,.72],[4,-.66],[12,-1.35]],
          [[9,.95],[2,.65],[3,.85]],[[0,.26],[1,-.3]],[[6,-.48],[7,.75],[10,.28],[11,.36]]]
    if j%3==1:basis+=[[[8,-2.],[9,.6],[6,.45]],[[10,1.],[11,-.3],[5,1.]]]
    if j%3==2:basis+=[[[3,1.3],[9,-.9]],[[7,-.6],[6,.78],[12,-.55]]]
    x.update(groups=basis,method='restricted contact update',source=sha('src/contact_fit.py'),knots=[8,7,9][j%3],
       radius=[.035,.068,.12,.09][j%4],epochs=9+2*(j%3),population=24,replicas=3,horizon=255+20*(j%3),
       scale=[.10,.16,.19,.25][j%4],candidate_count=7,hard_samples=(4 if j%2==0 else 6),focus=['force','knee','cadence'][j%3])
    return x
def restrict(z,normals,radius):
    # Bound changes on actual activations before testing each proposed policy.
    amp=np.sqrt(np.maximum(0.,np.einsum('ni,ij,nj->n',z,normals,z)))
    return z*np.minimum(1.,radius/np.maximum(1.e-12,amp))[:,None]
def sensitivity(w,inputs,mapper,n):
    h=np.tanh(np.tanh(inputs@w[0].T+w[1])@w[2].T+w[3])
    a=np.c_[h,np.ones(len(h))]
    gain=1.-np.square(np.tanh(h@w[4].T+w[5]))
    cols=[]
    for v in np.eye(n):
        u=mapper(v)
        out=(a@np.c_[u[4]-w[4],u[5]-w[5]].T)*gain
        cols.append(out.flatten())
    matrix=np.asarray(cols)
    return matrix@matrix.T/matrix.shape[1]+1.e-6*np.eye(n)
def guard(rows,w,normals):
    pp=rows[:normals];d=rows[normals:]
    def motion(x):
        return sum(r['ok'] and .74<=r['speed']<=1.08 and abs(r['drift'])<=.65 and r['repeated']==0 for r,y in x)
    return dict(loss=score_rows(pp,w)+.16*score_rows(d,w),safe=motion(pp),recovery=motion(d),hard=sum(r['clearance']< -1.e-8 for r,y in rows),all=[r for r,y in rows])
def local_pick(valid):
    baseline=valid[0]
    ok=[k for k,r in enumerate(valid) if r['hard']<=baseline['hard'] and r['safe']>=baseline['safe'] and r['recovery']>=baseline['recovery']]
    return min(ok,key=lambda k:valid[k]['loss'])
def coarse_pick(valid):
    b=valid[0]
    ids=sorted(range(1,len(valid)),key=lambda j:(max(0,valid[j]['hard']-b['hard']),max(0,b['safe']-valid[j]['safe']),valid[j]['loss']))
    return ids[:3]
def search(folder,path,c):
    check();assert H in ('A','B')
    assert c['method']=='restricted contact update' and c['source']==sha('src/contact_fit.py') and c['parent']==sha(path) and c['workers']==8
    assert c['split']=='train' and c['mode']=='bare' and c['trainable']=='human'
    split=read(Q/'first.json')
    assert sorted(c['hard'])==sorted(split['hard']) and sorted(c['normal']+c['hard'])==sorted(split['legal'])
    p=folder/'search';p.mkdir(exist_ok=True)
    if (p/'summary.json').exists():
        old=read(p/'summary.json');assert c==old['spec'] and old['proposal']==sha(p/'initial.npz');return
    start=time.time();cpu=measure()[0]
    rng=np.random.default_rng(c['seed']);w=weights(path);n=c['replicas'];m=c['population']
    k=c['knots'];groups=c['groups'];dim=k*len(groups)
    normals=c['normal'][:-18];probes=c['normal'][-18:-10]+c['hard'][:c['hard_samples']]
    checks=c['normal'][-10:]+c['hard'][c['hard_samples']:]
    assert not set(normals)&(set(probes)|set(checks)) and not set(probes)&set(checks)
    sub=ticks=0
    def accounting(runs):
        nonlocal sub,ticks
        ticks+=sum(r['steps'] for r,x in runs);sub+=sum(r['nsub'] for r,x in runs)
    def update(t):
        put(LOG/'stride.json',dict(name=folder.name,epoch=t,epochs=c['epochs']+2,ticks=ticks,physical=sub,updated=time.time()))
    with concurrent.futures.ProcessPoolExecutor(8,mp_context=multiprocessing.get_context('fork'),initializer=init_worker) as ex:
        first=list(ex.map(_original_sweep,[(i,335,w,True) for i in normals[:12]]))
        accounting(first)
        seq=[a for r,a in first if r['ok']]
        if not seq:raise ArithmeticError('no train cycles')
        beta,stats=response_direction(w,k,seq)
        def net(z):return tempo.policy(w,beta,z,groups)
        matrix=sensitivity(w,np.vstack([z['obs'][::4] for z in seq]),net,dim)
        assert np.isfinite(matrix).all() and np.linalg.eigvalsh(matrix).min()>0
        compressed(p/'directions.npz',beta=beta,metric=matrix)
        def run(pathname,params,ids,t):
            cp=p/(pathname+'.npz');f=cp.with_suffix('.json')
            if cp.exists() and f.exists():
                with np.load(cp) as a:
                    np.testing.assert_array_equal(a['params'],params);np.testing.assert_array_equal(a['ids'],ids);np.testing.assert_array_equal(a['basis'],beta)
                    raw=a['vectors']
                result=[(r,y if r['ok'] else None) for r,y in zip(read(f),raw,strict=True)]
            else:
                batch=[(i,t,net(z)) for z in params for i in ids]
                result=list(ex.map(wf.packet,batch))
                compressed(cp,params=params,ids=ids,basis=beta,vectors=[y if y is not None else np.zeros(816) for r,y in result])
                put(f,[r for r,y in result])
            assert len(result)==len(params)*len(ids) and all(r['i']==ids[j%len(ids)] and r['limit']==t and r['split']=='train' for j,(r,y) in enumerate(result))
            accounting(result);return result
        hist=[];archive=[];center=np.zeros(dim);best=center.copy();delta=center.copy()
        for it in range(c['epochs']):
            check()
            ids=[int(i) for i in rng.choice(normals,n,replace=False)]
            noise=rng.standard_normal((m//2,dim))*c['scale']*(1.-.50*it/c['epochs'])
            params=center+np.vstack([noise,-noise]);params[0]=0.;params[1]=best;params[2]=center
            if it:
                for j,factor in enumerate([.25,.6,1.,1.45],3):params[j]=best+factor*delta
                params[7]=.6*best
            params=restrict(np.clip(params,-1.9,1.9),matrix,c['radius'])
            d=run(f'epoch-{it:02}',params,ids,c['horizon'])
            loss,idx,delta,diag=wf.one_step(params,d,c)
            best=params[idx];top=params[np.argsort(loss)[:5]].mean(0)
            center=.45*best+.55*top+.24*delta
            hist.append(dict(ids=ids,baseline=loss[0],loss=loss[idx],winner=int(idx),fit=diag))
            if idx!=0:archive.append((loss[idx]-loss[0],best.copy()))
            update(it+1)
        opts=[np.zeros(dim)]
        for z in [restrict(center[None,:],matrix,c['radius'])[0]]+[a for _,a in sorted(archive,key=lambda u:u[0])]:
            if len(opts)>=c['candidate_count']:break
            if not any(np.allclose(z,a,rtol=0.,atol=1.e-7) for a in opts):opts.append(z)
        trials=run('probe',opts,probes,500);L=len(probes)
        prelim=[guard(trials[j:j+L],c['weights'],8) for j in range(0,len(trials),L)]
        finalists=[opts[0]]
        for i in coarse_pick(prelim):finalists.extend([opts[i],opts[i]*.45,opts[i]*.16])
        update(c['epochs']+1)
        trials=run('validation',finalists,checks,750);L=len(checks)
        valid=[guard(trials[j:j+L],c['weights'],10) for j in range(0,len(trials),L)]
        idx=local_pick(valid);winner=net(finalists[idx])
        compressed(p/'initial.npz',**{f'p{j}':a for j,a in enumerate(winner)})
        proof=list(ex.map(_original_sweep,[(i,750,winner,str(p/'heldout'/f'{i:02}.npz')) for i in checks]))
        accounting([(r,None) for r in proof])
        for x,y in zip(proof,valid[idx]['all'],strict=True):
            assert all(x[g]==y[g] for g in ('i','speed','drift','clearance','nsub','ok'))
        update(c['epochs']+2)
    put(p/'summary.json',dict(parent=c['parent'],spec=c,proposal=sha(p/'initial.npz'),stats=stats,epochs=hist,preliminary=prelim,probe=probes,
       checked=checks,validation=valid,selected=idx,physical_steps=sub,control_steps=ticks,cpu_s=measure()[0]-cpu,wall=time.time()-start,code=c['source'],ppo=False))
