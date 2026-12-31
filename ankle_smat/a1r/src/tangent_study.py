"""Closed-loop policy search, with speed and lateral constraints fitted on repeated training panels."""
from tangent_fit import *
from deep_study import measure,it,ppo,block,rank_check
import deep_study as prior
def settings(path,v,j,seed):
    c=prior.settings(path,v,j,seed);k=j%4
    c.update(fit_source=sha('src/tangent_fit.py'),family=sha('src/tangent_study.py'),outer=sha('src/tangent_run.py'),
       method='paired continuous walks with two projected equality constraints',focus=['support','yield','propulsion','timing'][k],
       count=32,starts=[2,2,3,2][k],frames=[304,362,284,416][k],epochs=[48,42,42,48][k],radius=[.20,.22,.19,.205][k],scale=[.062,.079,.049,.066][k],
       weights=[[.18,4.7,.28,3.5,1.6,.88,1.], [.24,6.55,.33,2.55,1.55,.91,.8], [.22,3.44,.35,4.6,1.68,1.15,.86], [.21,4.23,.29,3.87,2.6,.99,1.22]][k])
    for key in ['tempo','weight','seq','event']:del c[key]
    return c
def validate(c):
    v=read('queue/stride.json')
    assert c['split']=='train' and c['mode']=='bare' and c['trainable']=='human' and c['workers']==8
    assert c['count']==32 and c['epochs'] in (42,48) and c['window']==6 and c['starts'] in (2,3) and 280<=c['frames']<=420
    assert c['basis']==sha('src/deep_basis.py') and c['family']==sha('src/tangent_study.py') and c['outer']==sha('src/tangent_run.py')
    assert c['fit_source']==sha('src/tangent_fit.py') and sorted(c['normal'])==sorted(v['normal']) and sorted(c['hard'])==sorted(v['hard'])
    assert set(c['normal'][-20:]).isdisjoint(v['normal'][:22])
    assert len(c['share'])==3 and min(c['share'])>0 and abs(sum(c['share'])-1.)<1.e-8
    assert .1<c['radius']<=.22 and .01<c['scale']<.12 and min(c['ridge'])>0 and min(c['weights'])>0.
def estimate(pool,dst,key,w,basis,vectors,indices,limit,c):
    # Cache the actual responses to avoid spending the same experiments twice after a restart.
    check()
    if key not in ['validation','probe']:assert set(indices)<=set(c['normal'][:-20])
    assert set(indices)<=set(read('queue/stride.json')['legal']) and len(indices)==len(set(indices))
    n=len(indices);ids=list(indices)
    vectors=np.stack(vectors);mat,ix=np.unique(vectors,axis=0,return_inverse=True);ix=ix.ravel()
    dst=dst/key;file=dst.with_suffix('.npz');meta=dst.with_suffix('.json');stamp=dst.with_suffix('.ready')
    identity=dict(policy=c['parent'],parameters=arr(vectors),starts=ids,limit=limit,plan=hashlib.sha256(jsonstr(c).encode()).hexdigest(),
       directions=[arr(x) for piece in basis for x in piece])
    if stamp.exists():
        s=read(stamp)
        assert s['id']==identity and s['measurements']==sha(meta) and s['raw']==sha(file)
        q=read(meta)
        with np.load(file) as z:
            np.testing.assert_array_equal(z['unique'],mat)
            out=[(r,u if r['ok'] else None) for r,u in zip(q,z['wave'],strict=True)]
    else:
        req=[(i,limit,project(w,basis,z)) for z in mat for i in ids]
        out=list(pool.map(checked_packet,req))
        compressed(file,coeff=vectors,unique=mat,reverse=ix,wave=np.stack([u if u is not None else np.zeros(816) for r,u in out]))
        put(meta,[r for r,u in out]);put(stamp,dict(id=identity,measurements=sha(meta),raw=sha(file)))
    assert len(out)==n*len(mat)
    for j,(r,u) in enumerate(out):
        assert r['split']=='train' and r['i']==ids[j%n] and r['limit']==limit and r['ok']==(u is not None)
        assert arr(bank('train')['state'][r['i']])==r['hash']
    return [out[j*n:(j+1)*n] for j in ix],sum(r['nsub'] for r,u in out),sum(r['steps'] for r,u in out)
def choose_head(v):
    a=v[0]
    allowed=[i for i,r in enumerate(v) if r['eligible']>=a['eligible']-1 and r['hard']<=a['hard'] and r['safe']>=a['safe']-1 and r['recovery']>=a['recovery']-1]
    return min(allowed,key=lambda i:v[i]['loss']+.72*v[i]['hard']-.2*v[i]['recovery'])
def optimization(folder,path,c):
    validate(c);check()
    assert sha(path)==c['parent'] and H in ('A','B')
    dest=folder/'search';dest.mkdir(exist_ok=True,parents=True)
    file=dest/'summary.json'
    if file.exists():
        old=read(file);assert old['spec']==c and old['proposal']==sha(dest/'initial.npz')
        return old
    w=weights(path);rng=np.random.default_rng(c['seed'])
    start=time.time();cpu=measure()[0];ctrl=ns=0
    def progress(i):put(LOG/'stride.json',dict(name=folder.name,epoch=i,epochs=c['epochs']+2,ticks=ctrl,physical=ns,updated=time.time()))
    build=c['normal'][:-20];screen=c['normal'][-20:-10]+c['hard'][:4];hold=c['normal'][-10:]+c['hard'][4:]
    assert len(set(build+screen+hold))==89
    with concurrent.futures.ProcessPoolExecutor(8,mp_context=multiprocessing.get_context('fork'),initializer=init_worker) as pool:
        samples=list(pool.map(serialize_sweep,[(i,380,w,True) for i in build[:16]]))
        assert all(r['split']=='train' and r['hash']==arr(bank('train')['state'][r['i']]) for r,_ in samples)
        seq=[z for r,z in samples if r['ok']]
        ns+=sum(r['nsub'] for r,_ in samples);ctrl+=sum(r['steps'] for r,_ in samples)
        basis,fit,x=inverse_basis(w,c,seq)
        M=action_metric(w,basis,x)
        compressed(dest/'directions.npz',metric=M,**{f'layer{l}_{i}':d for l,v in enumerate(basis) for i,d in enumerate(v)})
        zero=np.zeros(NCOEF)
        for u,v in zip(project(w,basis,zero),w,strict=True):np.testing.assert_array_equal(u,v)
        def partial(label,params,indices,n):
            nonlocal ns,ctrl
            rows,s,k=estimate(pool,dest,label,w,basis,params,indices,n,c)
            ns+=s;ctrl+=k
            return rows
        # Precheck the full ordinary training pool, preserving every failed record.
        baseline=partial('admission',[zero],build,c['frames'])[0]
        viable=[r['i'] for r,y in baseline if r['ok'] and not r['repeated']]
        others=[i for i in build if i not in viable]
        if len(viable)<c['starts']:viable.extend(others[:c['starts']-len(viable)])
        keep=[zero];steps=[];panels=[];state=dict(actor=zero,base=None,path=zero,scale=c['scale'])
        for k in range(c['epochs']):
            if k%c['window']==0:
                ids=rng.choice(viable,c['starts'],replace=False).tolist()
                parent=[baseline[build.index(i)] for i in ids]
                top=partial(f'panel-{k:03}',[state['actor']],ids,c['frames'])[0] if np.any(state['actor']) else parent
                revert=grade(top,c)>grade(parent,c)+1.45
                if revert:state=dict(actor=zero,base=parent,path=zero,scale=c['scale'])
                else:state['base']=top
                state['scale']=max(state['scale'],.63*c['scale'])
                panels.append(dict(step=k,ordinary=ids,parent=grade(parent,c),initial=grade(state['base'],c),reverted=revert))
            def run(label,z):return partial(f'{label}-{k:03}',z,ids,c['frames'])
            state,r=trial_step(run,state,c,rng,k,M)
            steps.append(r)
            if (k+1)%c['window']==0:
                panels[-1]['final']=r['loss']
                if min(np.linalg.norm(a-state['actor']) for a in keep)>.005:keep.append(state['actor'].copy())
            progress(k+1)
        if len(keep)==1:keep.extend(cf.restrict(design(rng,k,c['scale'])[:3],M,c['radius']))
        def consider(label,z,indices,n):
            return [rank_check(g,c) for g in partial(label,z,indices,n)]
        test=consider('probe',keep,screen,605)
        choices=sorted(range(1,len(test)),key=lambda i:test[i]['loss'])[:3]
        options=[zero]
        for j in choices:options.extend(keep[j]*a for a in (1.,.69,.37))
        progress(c['epochs']+1)
        results=consider('validation',options,hold,1110);selected=choose_head(results)
        model=project(w,basis,options[selected])
        compressed(dest/'initial.npz',**{f'p{i}':a for i,a in enumerate(model)})
        proof=list(pool.map(serialize_sweep,[(i,1110,model,str(dest/'heldout'/f'{i:02}.npz')) for i in hold]))
        ns+=sum(r['nsub'] for r in proof);ctrl+=sum(r['steps'] for r in proof)
        for r,u in zip(proof,results[selected]['all'],strict=True):
            assert all(r[k]==u[k] for k in ('speed','drift','clearance','nsub','ok','i'))
        progress(c['epochs']+2)
    result=dict(spec=c,code=c['family'],parent=c['parent'],proposal=sha(dest/'initial.npz'),fit=fit,admitted=len(viable),
       panels=panels,epochs=steps,probe=screen,preliminary=test,checked=hold,validation=results,selected=int(selected),
       physical_steps=ns,control_steps=ctrl,cpu_s=measure()[0]-cpu,wall=time.time()-start,ppo=False)
    put(file,result);return result
def install_tangent():
    prior.optimization=optimization
    prior.install_deep()
