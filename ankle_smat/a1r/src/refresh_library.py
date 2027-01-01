"""Re-estimate legal recovery demonstrations for a specific parent. Never train from a development trajectory."""
from host_gate import require_worker
require_worker()
from recovery_replay import *
from tasks import measure,check
EMPTY=np.empty((0,26),'f')
def curriculum(v,a):
    hard=list(v['hard']);normal=list(dict.fromkeys(a['matched'].values()))
    assert hard==a['hard'] and len(set(hard))==12 and len(normal)==11
    assert set(normal)<=set(a['normal'])<=set(v['normal']) and not set(hard)&set(normal)
    assert len(v['legal'])==89 and set(v['legal'])==set(hard+v['normal'])==set(range(96))-set(a['invalid'])
    return hard,normal
def cache_jobs(pool,root,name,jobs):
    check()
    # A complete batch may be read on resume. Only tasks identical down to their residual arrays are reused.
    file=root/'batches'/(name+'.npz');receipt=file.with_suffix('.json')
    info=[(int(i),sha(path),arr(delta),len(delta),delta.dtype.str,tail,str(save)) for i,path,delta,tail,save in jobs]
    signature=hashlib.sha256(jsonstr(info).encode()).hexdigest()
    if receipt.exists():
        doc=read(receipt)
        assert doc['id']==signature and doc['npz']==sha(file)
        rows=doc['rows']
    else:
        rows=list(pool.map(replay,jobs))
        compressed(file,n=[len(u) for i,x,u,t,s in jobs],residual=np.vstack([u for i,x,u,t,s in jobs]))
        put(receipt,dict(id=signature,npz=sha(file),keys=info,rows=rows))
    for (i,p,u,t,d),r in zip(jobs,rows,strict=True):
        assert r['index']==i and r['mode']=='bare' and r['split']=='train' and r['frames']==len(u) and r['state']==arr(bank('train')['state'][i])
        if d:assert r['policy']==sha(p) and sha(Path(d)/f'{i:02}.npz')==r['archive']
    return rows
def time_scale(u,n):
    if not len(u):return np.zeros((n,26),'f')
    return np.array([np.interp(np.arange(n)/n,np.arange(len(x)+1)/len(x),np.r_[x,0.]) for x in u.T],dtype='f').T
def recover_one(i,path,prior,base,run,seed):
    assert not base['valid']
    rng=np.random.default_rng([seed,i]);x=EMPTY;best=base;record=[]
    for n,dim,knots,spread in [(25,12,3,.16),(50,12,5,.19),(100,26,7,.15),(155,26,9,.17)]:
        # Keep the start fixed when lengthening the prefix. Longer proposals finish before 5 s.
        keep=np.pad(x,((0,n-len(x)),(0,0)))
        old=time_scale(prior,n)
        mean=np.zeros((knots,dim));std=np.full_like(mean,spread)
        ranked={};prefix=keep
        for gen in range(4):
            z=rng.normal(size=(32,knots,dim))*std+mean
            if gen==0:
                sets=[keep,old,np.zeros_like(old),.6*old+.4*keep]
            else:sets=[prefix]
            d=[np.clip(sets[k%len(sets)]+recovery.residual(p,n),-1.25,1.25).astype('f') for k,p in enumerate(z)]
            batch=run(f'{i:02}-{n}-{gen}',[(i,path,u,n+47,None) for u in d])
            order=np.argsort([r['loss'] for r in batch],kind='stable')
            elite=order[:6]
            for j in elite:ranked[arr(d[j])]=(batch[j]['loss'],d[j])
            if gen==0:
                prefix=sets[order[0]%len(sets)]
                near=[int(j) for j in order if j%len(sets)==order[0]%len(sets)][:4]
                elite=np.asarray(near)
            mean=.22*mean+.78*z[elite].mean(0)
            std=np.maximum(.035,.34*std+.66*z[elite].std(0))
            record.append(dict(frames=n,epoch=gen,clear=sum(not r['fall'] and r['first'] is None for r in batch),best=batch[order[0]]))
        candidates=[u for loss,u in sorted(ranked.values(),key=lambda item:item[0])[:8]]
        rows=run(f'{i:02}-{n}-proof',[(i,path,u,500,None) for u in candidates])
        j=min(range(len(rows)),key=lambda k:(not rows[k]['valid'],rows[k]['first'] is not None,rows[k]['loss']))
        if rows[j]['valid'] or rows[j]['loss']<best['loss']:x=candidates[j];best=rows[j]
        if best['valid']:break
    return x,best,record
def create_library(root,path,seed,name,source,audit,v,slots=8):
    check();allow('R1_recovery');hard,normal=curriculum(v,audit)
    assert source.name=='R1_rolling' and path.name=='latest.npz'
    assert (H=='A' and slots==8 and root.parent.parent==OUT/'candidates') or require_worker() in ('A','B')
    root.mkdir(parents=True,exist_ok=True)
    meta=dict(parent=sha(path),seed=seed,hard=hard,controls=normal,invalid=audit['invalid'],mode='bare',split='train',source=sha(source/'summary.json'),
              prior=sha('src/recovery_replay.py'),code=sha('src/refresh_library.py'),ppo=False,name=name)
    if (root/'config.json').exists():assert read(root/'config.json')==meta
    else:put(root/'config.json',meta)
    if (root/'summary.json').exists():
        doc=read(root/'summary.json');assert doc['meta']==meta
        return doc
    cpu=measure()[0] if H=='A' else 0.;start=time.time();ticks=sub=0;tasks=hard+normal
    with concurrent.futures.ProcessPoolExecutor(slots,mp_context=multiprocessing.get_context('fork'),initializer=init_worker) as pool:
        def run(tag,jobs):
            nonlocal sub,ticks
            b=cache_jobs(pool,root,tag,jobs)
            sub+=sum(r['steps'] for r in b);ticks+=sum(r['ticks'] for r in b)
            if H=='A':put(LOG/'stride.json',dict(name=name,epoch=len(done),epochs=len(hard)+1,ticks=ticks,physical=sub,updated=time.time(),detail=tag))
            return b
        done=[];methods={};answers={};trials={}
        raw=run('parent',[(i,path,EMPTY,500,root/'parent') for i in tasks])
        prior={i:library(source,i) for i in hard}
        old=run('unadapted',[(i,path,prior[i],500,None) for i in hard])
        for i,r in zip(tasks,raw,strict=True):
            if r['valid']:
                methods[str(i)]='autonomous';answers[i]=(EMPTY,r)
            elif i in hard:
                p=old[hard.index(i)]
                if p['valid']:
                    methods[str(i)]='transferred';answers[i]=(prior[i],p)
                else:
                    u,outcome,record=recover_one(i,path,prior[i],r,run,seed)
                    trials[str(i)]=record
                    methods[str(i)]='adapted' if outcome['valid'] else 'unsolved'
                    answers[i]=(u,outcome)
            else:
                methods[str(i)]='rejected control';answers[i]=(EMPTY,r)
            if i in hard:done.append(i)
        # Independent replay of every selection. Archive failed attempts, too.
        proof=run('proof',[(i,path,answers[i][0],500,root/('teachers' if answers[i][1]['valid'] else 'failures')) for i in tasks])
        for i,r in zip(tasks,proof,strict=True):
            for k,y in answers[i][1].items():assert r[k]==y,(i,k,r[k],y)
    accepted=[r['index'] for r in proof if r['valid']]
    diff=[i for i in hard if i in accepted and methods[str(i)]!='autonomous']
    retain=[i for i in accepted if i not in diff]
    doc=dict(meta=meta,records=proof,baseline=raw,previous=old,method=methods,search=trials,accepted=accepted,difficult=diff,hold=retain,
           unsolved=sorted(set(hard)-set(accepted)),control_success=sorted(set(normal)&set(accepted)),physical_steps=sub,control_steps=ticks,
           cpu_s=measure()[0]-cpu if H=='A' else None,wall=time.time()-start)
    put(root/'summary.json',doc)
    return doc
def fresh_samples(folder,mode):
    doc=read(folder/'summary.json');s=doc['meta'];v=read('queue/stride.json')
    assert mode==s['mode']=='bare' and s['split']=='train' and s['ppo'] is False and s['code']==sha('src/refresh_library.py')
    assert set(s['controls'])<=set(v['normal']) and s['hard']==v['hard'] and not set(s['invalid'])&set(doc['accepted'])
    assert set(doc['difficult'])<=set(v['hard']) and set(doc['accepted'])==set(doc['difficult']+doc['hold']) and not set(doc['difficult'])&set(doc['hold'])
    x=[];y=[];mask=[];records=[]
    for i in doc['accepted']:
        p=folder/'teachers'/f'{i:02}.npz';r=read(p.with_suffix('.json'))
        assert r==next(a for a in doc['records'] if a['index']==i)
        assert i in v['legal'] and r['state']==arr(bank('train')['state'][i]) and r['mode']==mode and r['split']=='train'
        assert r['valid'] and not r['fall'] and r['first'] is None and r['ticks']==500 and r['steps']==12000 and r['margin']>=-1.e-8
        assert r['archive']==sha(p) and r['policy']==s['parent'] and doc['baseline'][(s['hard']+s['controls']).index(i)]['valid']==(i in doc['hold'])
        with np.load(p) as z:
            teach=i in doc['difficult'];n=r['frames']
            assert (0<n<250 if teach else n==0) and arr(z['action'])==r['control']
            np.testing.assert_array_equal(z['baseline'][n:],z['action'][n:])
            ids=np.arange(n) if teach else np.arange(0,500,2)
            x.extend(z['obs'][ids]);y.extend(z['action'][ids]);mask.extend([teach]*len(ids))
        records.append((i,len(ids),teach))
    assert any(mask) and not all(mask)
    return np.array(x,'f'),np.array(y,'f'),np.asarray(mask,bool),records
def probe(name):
    assert require_worker() in ('A','B')
    source=Path('servers/A/output')
    path=source/'candidates'/name/'latest.npz';root=Path('logs')/('fit-'+name)
    q=create_library(root,path,226132,name,source/'R1_rolling',read(source/'R1_audit/summary.json'),read('queue/stride.json'),5)
    print(name,q['method'],q['physical_steps'],q['wall'],flush=True)
    if q['difficult']:print(fresh_samples(root,'bare')[-1])
if __name__=='__main__':probe(sys.argv[1])
