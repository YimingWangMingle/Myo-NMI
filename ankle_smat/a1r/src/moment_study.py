"""Estimate and reduce reliance on the knee extension stop without changing any joint properties."""
from moment_update import *
from deep_study import measure,it,ppo,block,rank_check
import deep_study as prior
def settings(path,v,j,seed):
    c=prior.settings(path,v,j,seed);k=j%4
    # The two pilot experiments use the first 27 normal training entries.
    reserve=[i for i in c['normal'] if i not in v['normal'][:27]][-20:]
    c['normal']=[i for i in c['normal'] if i not in reserve]+reserve
    c.update(fit_source=sha('src/moment_update.py'),family=sha('src/moment_study.py'),outer=sha('src/moment_run.py'),
        observer=sha('src/moment_probe.py'),method='moment and gait response on two alternating supports',
        focus=['reaction','shank','support','transfer'][k],brake=[.038,.018,.050,.015][k],bend=[11.,9.,12.,10.][k],
        guard=[.32,.18,.66,.37][k],ridge_fit=[.0002,.00035,.00046,.00023][k],stop_cost=[[9.,2.],[7.,1.2],[13.,2.5],[6.,1.15]][k],
        count=32,starts=[2,3,2,2][k],frames=[334,285,374,415][k],epochs=[48,42,48,42][k],radius=[.205,.211,.19,.219][k],scale=[.097,.079,.115,.083][k],
        weights=[[.19,4.15,.34,3.89,1.6,.72,1.17],[.21,4.7,.32,4.12,1.66,.95,.97],[.23,4.58,.44,3.47,1.75,.98,.87],[.19,3.85,.39,4.56,2.42,.94,1.1]][k])
    for key in ['tempo','weight','seq','event','basis','share','offset','protect','ridge','damping']:del c[key]
    return c
def validate(c):
    v=read('queue/stride.json')
    assert c['split']=='train' and c['mode']=='bare' and c['trainable']=='human' and c['workers']==8
    assert c['count']==32 and c['epochs'] in (42,48) and c['window']==6 and c['starts'] in (2,3) and 280<=c['frames']<=420
    assert c['observer']==sha('src/moment_probe.py') and c['family']==sha('src/moment_study.py') and c['outer']==sha('src/moment_run.py')
    assert c['fit_source']==sha('src/moment_update.py') and sorted(c['normal'])==sorted(v['normal']) and sorted(c['hard'])==sorted(v['hard'])
    assert set(c['normal'][-20:]).isdisjoint(v['normal'][:27])
    assert 0.<c['brake']<.09 and 6.<=c['bend']<=13. and .01<c['guard']<1. and .0001<=c['ridge_fit']<.002
    assert .1<c['radius']<=.22 and .01<c['scale']<.12 and min(c['weights'])>0 and .5<min(c['stop_cost'])<=max(c['stop_cost'])<15.
def estimate(pool,dst,key,w,basis,vectors,indices,limit,c):
    # Cache the actual responses to avoid spending the same experiments twice after a restart.
    check()
    if key not in ['validation','probe']:assert set(indices)<=set(c['normal'][:-20])
    assert set(indices)<=set(read('queue/stride.json')['legal']) and len(indices)==len(set(indices))
    n=len(indices);ids=list(indices)
    vectors=np.stack(vectors);mat,ix=np.unique(vectors,axis=0,return_inverse=True);ix=ix.ravel()
    dst=dst/key;file=dst.with_suffix('.npz');meta=dst.with_suffix('.json');stamp=dst.with_suffix('.ready')
    identity=dict(policy=c['parent'],parameters=arr(vectors),starts=ids,limit=limit,plan=hashlib.sha256(jsonstr(c).encode()).hexdigest(),
       directions=arr(basis))
    if stamp.exists():
        s=read(stamp)
        assert s['id']==identity and s['measurements']==sha(meta) and s['raw']==sha(file)
        q=read(meta)
        with np.load(file) as z:
            np.testing.assert_array_equal(z['unique'],mat)
            out=[(r,u if r['ok'] else None) for r,u in zip(q,z['wave'],strict=True)]
    else:
        req=[(i,limit,apply(w,basis,z)) for z in mat for i in ids]
        out=list(pool.map(packet_moment,req))
        compressed(file,coeff=vectors,unique=mat,reverse=ix,wave=np.stack([u if u is not None else np.zeros(816) for r,u in out]))
        put(meta,[r for r,u in out]);put(stamp,dict(id=identity,measurements=sha(meta),raw=sha(file)))
    assert len(out)==n*len(mat)
    for j,(r,u) in enumerate(out):
        assert r['split']=='train' and r['i']==ids[j%n] and r['limit']==limit and r['ok']==(u is not None)
        assert arr(bank('train')['state'][r['i']])==r['hash']
    return [out[j*n:(j+1)*n] for j in ix],sum(r['nsub'] for r,u in out),sum(r['steps'] for r,u in out)
def choose_head(v):
    a=v[0]
    allowed=[i for i,r in enumerate(v) if r['eligible']>=a['eligible'] and r['hard']<=a['hard'] and r['safe']>=a['safe'] and r['recovery']>=a['recovery']-1]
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
    train=c['normal'][:-20];screen=c['normal'][-20:-10]+c['hard'][:4];hold=c['normal'][-10:]+c['hard'][4:]
    assert len(set(train+screen+hold))==89
    with concurrent.futures.ProcessPoolExecutor(8,mp_context=multiprocessing.get_context('fork'),initializer=init_worker) as pool:
        samples=list(pool.map(serialize_sweep,[(i,380,w,True) for i in train[:16]]))
        assert all(r['split']=='train' and r['hash']==arr(bank('train')['state'][r['i']]) for r,_ in samples)
        seq=[z for r,z in samples if r['ok']]
        ns+=sum(r['nsub'] for r,_ in samples);ctrl+=sum(r['steps'] for r,_ in samples)
        basis,fit,x=build(w,seq,c)
        M=cf.sensitivity(w,x,lambda coeff:apply(w,basis,coeff),len(basis))
        assert np.linalg.eigvalsh(M).min()>0.
        compressed(dest/'directions.npz',metric=M,coeff=basis)
        zero=np.zeros(44)
        for u,v in zip(apply(w,basis,zero),w,strict=True):np.testing.assert_array_equal(u,v)
        def partial(label,params,indices,n):
            nonlocal ns,ctrl
            rows,s,k=estimate(pool,dest,label,w,basis,params,indices,n,c)
            ns+=s;ctrl+=k
            return rows
        # Precheck the full ordinary training pool, preserving every failed record.
        baseline=partial('admission',[zero],train,c['frames'])[0]
        viable=[r['i'] for r,y in baseline if r['ok'] and not r['repeated']]
        others=[i for i in train if i not in viable]
        if len(viable)<c['starts']:viable.extend(others[:c['starts']-len(viable)])
        keep=[zero];steps=[];panels=[];state=dict(actor=zero,base=None,path=zero,scale=c['scale'])
        for k in range(c['epochs']):
            if k%c['window']==0:
                ids=rng.choice(viable,c['starts'],replace=False).tolist()
                parent=[baseline[train.index(i)] for i in ids]
                top=partial(f'panel-{k:03}',[state['actor']],ids,c['frames'])[0] if np.any(state['actor']) else parent
                revert=score(top,c)>score(parent,c)+1.45
                if revert:state=dict(actor=zero,base=parent,path=zero,scale=c['scale'])
                else:state['base']=top
                state['scale']=max(state['scale'],.63*c['scale'])
                panels.append(dict(step=k,ordinary=ids,parent=score(parent,c),initial=score(state['base'],c),reverted=revert))
            def run(label,z):return partial(f'{label}-{k:03}',z,ids,c['frames'])
            state,r=moment_step(run,state,c,rng,k,M)
            steps.append(r)
            if (k+1)%c['window']==0:
                panels[-1]['final']=r['loss']
                if min(np.linalg.norm(a-state['actor']) for a in keep)>.005:keep.append(state['actor'].copy())
            progress(k+1)
        if len(keep)==1:keep.extend(cf.restrict(pairs(rng,k,c['scale'])[:3],M,c['radius']))
        def consider(label,z,indices,n):
            return [rank_finish(g,c) for g in partial(label,z,indices,n)]
        test=consider('probe',keep,screen,605)
        choices=sorted(range(1,len(test)),key=lambda i:test[i]['loss'])[:3]
        options=[zero]
        for j in choices:options.extend(keep[j]*a for a in (1.,.69,.37))
        progress(c['epochs']+1)
        results=consider('validation',options,hold,1110);selected=choose_head(results)
        model=apply(w,basis,options[selected])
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
def install_moment():
    prior.optimization=optimization
    prior.install_deep()
