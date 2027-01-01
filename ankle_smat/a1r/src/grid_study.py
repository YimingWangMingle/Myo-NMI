"""Rebuild the speed and load archive on fresh training panels. Every candidate is a single human MLP."""
from support_archive import *
import moment_study as parent_study
REF=Path('queue','sharing-reference.json')
def signals_reference():
    data=read(REF)
    assert data['split']=='development subjects' and data['n']==7 and data['source']==evidence_digest('src/share_window.py',data['source'],'grid')
    assert data['reference']==sha('reference/dev_reference.npz') and data['signals']==sw.SERIES and data['phase']==sw.STEPS.tolist()
    assert data['weights']==sw.METRICS and np.shape(data['curve'])==(2,9,18) and np.isfinite(data['curve']).all()
    assert len(data['metrics'])==10 and np.isfinite(data['metrics']).all()
    return data
from provenance import producer,evidence_digest
def settings(path,v,j,seed):
    p=parent_study.settings(path,v,j,seed)
    k=j%4
    base={name:p[name] for name in ('normal','hard','split','mode','trainable','workers','seed','parent')}
    return dict(base,signals=signals_reference(),signal_sha=sha(REF),archive=sha('src/support_archive.py'),packet=sha('src/contact_grid.py'),
        family=sha('src/grid_study.py'),outer=sha('src/grid_run.py'),method='cross-panel speed and simultaneous load map',
        focus=['support','range','drive','clearance'][k],ridge_fit=[.00039,.00027,.00016,.00045][k],
        guard=[.3,.45,.12,.21][k],scale=[.079,.124,.097,.072][k],radius=[.312,.36,.329,.282][k],shift=[.012,.062,-.045,-.012][k],
        epochs=[96,90,108,96][k],count=32,window=[12,10,12,8][k],starts=[3,3,2,3][k],frames=[291,303,364,347][k],
        weights=[[.27,2.12,.45,3.62,1.19,.91,1.06],[.31,2.7,.42,2.78,1.36,.83,1.01],[.2,1.86,.39,3.84,1.95,1.02,1.13],[.32,3.08,.54,2.41,1.79,.89,1.07]][k])
def validate(c,*,archived=False):
    def source(p):return producer(p,'grid' if p in ('src/support_archive.py','src/contact_grid.py') else 'grid') if archived else sha(p)
    v=read('queue/stride.json')
    assert c['split']=='train' and c['mode']=='bare' and c['trainable']=='human' and c['workers']==8 and c['count']==32
    assert c['signal_sha']==sha(REF) and c['signals']==signals_reference()
    assert c['archive']==source('src/support_archive.py') and c['packet']==source('src/contact_grid.py')
    assert c['family']==source('src/grid_study.py') and c['outer']==source('src/grid_run.py')
    assert sorted(c['normal'])==sorted(v['normal']) and sorted(c['hard'])==sorted(v['hard'])
    assert set(c['normal'][-20:]).isdisjoint(v['normal'][:27])
    assert 260<=c['frames']<=380 and c['starts'] in (2,3) and c['window'] in (8,10,12)
    assert c['epochs']%c['window']==0 and 88<=c['epochs']<=108 and len(c['weights'])==7 and min(c['weights'])>0.
    assert .12<=c['radius']<=.4 and .03<=c['scale']<=.14 and 0.<c['guard']<.8 and .0001<=c['ridge_fit']<=.001 and abs(c['shift'])<.08
def acquire(pool,folder,key,w,basis,vectors,indices,n,c):
    check()
    folder.mkdir(parents=True,exist_ok=True)
    ids=list(indices)
    if key not in ['probe','validation']:assert set(ids)<=set(c['normal'][:-20])
    assert len(set(ids))==len(ids) and set(ids)<=set(read('queue/stride.json')['legal'])
    matrix=np.stack(vectors)
    z,inv=np.unique(matrix,axis=0,return_inverse=True);inv=inv.ravel()
    tag=folder/key;data=tag.with_suffix('.npz');log=tag.with_suffix('.json');ok=tag.with_suffix('.ready')
    spec=dict(plan=hashlib.sha256(jsonstr(c).encode()).hexdigest(),actions=arr(matrix),ids=ids,n=n,directions=arr(basis))
    if ok.exists():
        r=read(ok)
        assert r['spec']==spec and r['raw']==sha(data) and r['rows']==sha(log)
        with np.load(data) as a:
            np.testing.assert_array_equal(a['unique'],z)
            jobs=[(r,y if r['ok'] else None) for r,y in zip(read(log),a['contacts'],strict=True)]
    else:
        req=[(i,n,apply(w,basis,x)) for x in z for i in ids]
        jobs=list(pool.map(sample,req))
        compressed(data,actions=matrix,unique=z,inv=inv,contacts=[u if u is not None else np.zeros((2,9,18)) for r,u in jobs])
        put(log,[r for r,u in jobs]);put(ok,dict(spec=spec,raw=sha(data),rows=sha(log)))
    m=len(ids);assert len(jobs)==len(z)*m
    for j,(r,y) in enumerate(jobs):
        assert r['split']=='train' and r['i']==ids[j%m] and r['hash']==arr(bank('train')['state'][r['i']]) and r['limit']==n
        assert r['ok']==(y is not None)
    return [jobs[k*m:(k+1)*m] for k in inv],sum(r['nsub'] for r,u in jobs),sum(r['steps'] for r,u in jobs)
def report(rows,c):
    assert len(rows) in (14,18)
    valid=[x for x in rows[:10] if x[0]['ok']]
    safe=[x for x in valid if good(x[0])]
    n=len(safe);hard=sum(r['clearance']<-1.e-8 for r,y in rows)
    rec=sum(bool(good(r)) for r,y in rows[10:])
    med=np.median([r['err'] for r,y in safe],0) if safe else None
    shape=score_group(safe or valid,c) if valid else 200.
    cost=shape+1.04*(10-n)+2.45*(10-len(valid))+.95*hard+.62*(len(rows)-10-rec)
    return dict(safe=n,eligible=len(valid),hard=hard,recovery=rec,quality=shape,loss=cost,median=med,all=[r for r,y in rows])
def nominate(results):
    a=results[0]
    options=[k for k,b in enumerate(results) if b['eligible']>=a['eligible'] and b['hard']<=a['hard'] and b['safe']>=a['safe'] and b['recovery']>=a['recovery']-1]
    return min(options,key=lambda k:results[k]['loss'])
def propose(round_no,book,pool,c,rng,M):
    # Restart local variation on a different launch panel. Re-score the prior elites before reuse.
    origin=np.zeros(DIM);vel=origin.copy()
    scale=c['scale']*(.82 if round_no%2 else 1.)
    steps=[]
    for g in range(c['window']):
        def run(label,z):return pool(label,g,z)
        old=vel.copy()
        vel,scale,rec=evolve(run,book,c,rng,g,M,vel,scale)
        # The rank query can return an equally good first trial. Keep the old search direction on ties.
        rec['improved']=rec['loss']<rec['initial']
        if not rec['improved']:
            rec['applied']=-1
            vel=.62*old
            scale=max(.009,rec['scale']*.78)
        steps.append(rec)
    return steps,frontiers(book)
def unique(vectors):
    keep=[]
    for z in vectors:
        if not keep or min(np.linalg.norm(y-z) for y in keep)>.025:keep.append(z)
    return keep
def optimization(folder,path,c):
    validate(c);check()
    assert sha(path)==c['parent'] and H in ('A','B')
    dest=folder/'search';dest.mkdir(exist_ok=True,parents=True);f=dest/'summary.json'
    if f.exists():
        d=read(f);assert d['spec']==c and d['proposal']==sha(dest/'initial.npz')
        return d
    w=weights(path);rng=np.random.default_rng(c['seed'])
    start=time.time();cpu=measure()[0];ctrl=ns=0
    train=c['normal'][:-20];screen=c['normal'][-20:-10]+c['hard'][:4];hold=c['normal'][-10:]+c['hard'][4:]
    assert len(set(train+screen+hold))==89
    def progress(i):put(LOG/'stride.json',dict(name=folder.name,epoch=i,epochs=c['epochs']+2,ticks=ctrl,physical=ns,updated=time.time()))
    with concurrent.futures.ProcessPoolExecutor(8,mp_context=multiprocessing.get_context('fork'),initializer=init_worker) as workers:
        samples=list(workers.map(serialize_sweep,[(i,365,w,True) for i in train[:16]]))
        assert all(r['split']=='train' and r['hash']==arr(bank('train')['state'][r['i']]) for r,_ in samples)
        ns+=sum(r['nsub'] for r,_ in samples);ctrl+=sum(r['steps'] for r,_ in samples)
        beta,fit,X=recruitment(w,[d for r,d in samples if r['ok']],c);zero=np.zeros(DIM)
        M=cf.sensitivity(w,X,lambda p:apply(w,beta,p),DIM)
        assert np.linalg.eigvalsh(M).min()>0.
        compressed(dest/'directions.npz',metric=M,coeff=beta)
        for a,b in zip(apply(w,beta,zero),w,strict=True):np.testing.assert_array_equal(a,b)
        def assess(key,z,ids,n):
            nonlocal ctrl,ns
            out,s,j=acquire(workers,dest,key,w,beta,z,ids,n,c)
            ctrl+=j;ns+=s
            return out
        n=c['frames'];base=assess('admission',[zero],train,n)[0]
        viable=[r['i'] for r,y in base if cell(with_cost(zero,[(r,y)],c)) is not None]
        assert len(viable)>=c['starts']
        order=[];panels=[];steps=[];carry=[zero];keep=[zero]
        for a in range(c['epochs']//c['window']):
            if len(order)<c['starts']:order=rng.permutation(viable).tolist()
            ids=order[:c['starts']];order=order[c['starts']:]
            z=[base[train.index(i)] for i in ids]
            book={};initial=with_cost(zero,z,c);add(book,initial)
            assert len(book)
            if len(carry)>1:
                trials=assess(f'cross-{a:02}',carry[1:],ids,n)
                for coef,row in zip(carry[1:],trials,strict=True):add(book,with_cost(coef,row,c))
            entry=frontiers(book)[0]
            def take(label,g,z):
                index=g+a*c['window']
                result=assess(f'{label}-{index:03}',z,ids,n)
                if label=='predict':progress(index+1)
                return result
            trace,elites=propose(a,book,take,c,rng,M)
            assert elites[0]['loss']<=entry['loss']<=initial['loss']
            panels.append(dict(step=len(steps),ordinary=ids,parent=initial['loss'],entry=entry['loss'],end=elites[0]['loss'],cells=len(book)))
            steps.extend(trace)
            carry=unique([zero]+[x['parameters'] for x in elites])
            keep=unique(keep+[elites[0]['parameters'],elites[1+a%4]['parameters']])
        if len(keep)<2:keep.extend(cf.restrict(rng.normal(0.,.026,(2,DIM)),M,c['radius']))
        def choose(name,z,ids,n):return [report(g,c) for g in assess(name,z,ids,n)]
        probe=choose('probe',keep,screen,572);progress(c['epochs']+1)
        options=[zero]
        for j in sorted(range(1,len(probe)),key=lambda j:probe[j]['loss'])[:4]:
            options.extend([keep[j],.73*keep[j],.42*keep[j]])
        tests=choose('validation',options,hold,1110);selected=nominate(tests)
        model=apply(w,beta,options[selected])
        compressed(dest/'initial.npz',**{f'p{i}':p for i,p in enumerate(model)})
        proof=list(workers.map(serialize_sweep,[(i,1110,model,str(dest/'heldout'/f'{i:02}.npz')) for i in hold]))
        ns+=sum(r['nsub'] for r in proof);ctrl+=sum(r['steps'] for r in proof)
        for r,u in zip(proof,tests[selected]['all'],strict=True):
            assert all(r[k]==u[k] for k in ('speed','drift','clearance','nsub','i','fall','hash'))
            assert r['ok']==u['ok'] or (r['ok'] and not u['ok'] and u.get('detail')=='no complete exchanges on one or both sides')
        progress(c['epochs']+2)
    result=dict(spec=c,code=c['family'],parent=c['parent'],proposal=sha(dest/'initial.npz'),fit=fit,admitted=len(viable),
       panels=panels,epochs=steps,probe=screen,preliminary=probe,checked=hold,validation=tests,selected=int(selected),
       physical_steps=ns,control_steps=ctrl,cpu_s=measure()[0]-cpu,wall=time.time()-start,ppo=False)
    put(f,result)
    return result
def install_grid():
    prior.optimization=optimization
    prior.install_deep()
