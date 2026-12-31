"""Join short four-contact sensitivity measurements with independent, uninterrupted training starts."""
from deep_basis import *
from tasks import check,measure
import intervention as it
import ppo,block
def settings(path,v,j,seed):
    q=spec(j);rng=np.random.default_rng(seed)
    normal=rng.permutation(v['normal']).tolist();hard=rng.permutation(v['hard']).tolist()
    # Keep the first sixteen used in exploratory work out of the two later training checks.
    chosen=[i for i in normal if i not in v['normal'][:22]]
    normal=[i for i in normal if i not in chosen[-20:]]+chosen[-20:]
    k=j%4
    q.update(parent=sha(path),normal=normal,hard=hard,seed=seed,epochs=[42,48,54,42][k],count=40,workers=8,
        basis=sha('src/deep_basis.py'),family=sha('src/deep_study.py'),outer=sha('src/deep_run.py'),
        seq=sha('src/sequence_probe.py'),event=sha('src/sequence_event.py'),focus=['balance','knee','pace','loading'][k],
        weights=[[.2,3.1,.28,4.2,1.84,.75,1.06],[.21,4.8,.35,4.,1.35,.73,.74],[.22,2.77,.27,4.6,2.32,.98,1.1],[.19,3.2,.26,5.6,1.92,.61,.89]][k],
        starts=[1,1,2,1][k],frames=[369,426,323,456][k],tempo=[.88,1.1,1.24,.95][k],window=6,method='three-layer human policy search with sustained speed and heading tests')
    return q
def validate(c):
    v=read('queue/stride.json')
    assert c['split']=='train' and c['mode']=='bare' and c['trainable']=='human' and c['workers']==8
    assert c['count']==40 and c['epochs'] in (42,48,54) and c['window']==6 and c['starts'] in (1,2) and 320<=c['frames']<=460
    assert c['basis']==sha('src/deep_basis.py') and c['family']==sha('src/deep_study.py') and c['outer']==sha('src/deep_run.py')
    assert c['seq']==sha('src/sequence_probe.py') and c['event']==sha('src/sequence_event.py')
    assert sorted(c['normal'])==sorted(v['normal']) and sorted(c['hard'])==sorted(v['hard'])
    assert set(c['normal'][-20:]).isdisjoint(v['normal'][:22])
    assert len(c['share'])==3 and min(c['share'])>0 and abs(sum(c['share'])-1.)<1.e-8
    assert 0.<c['radius']<=.22 and .01<c['scale']<.12 and min(c['ridge'])>0 and min(c['weights'])>0 and c['weight']>0.
def sustained(r,y,c):
    # The short window alone can trade away speed. These terms use a separate unmodified reset and its own signals.
    q=dict(r,usable=bool(r['ok']))
    if not r['ok']:return q,None
    a=y[:808].reshape(2,4,101)
    s=y[808:814].reshape(2,3)
    shape=a*np.sqrt(np.array(c['weights'][:4])[None,:,None]/202.)
    risk=np.r_[(r['speed']-.9)/.046,r['drift']/(.031*r['steps']/HZ),2.85*r['repeated'],np.maximum(.022-r['clearance'],0.)/.013,
               np.maximum(0.,abs(r['speed']-.9)-.075)/.022]
    vals=np.r_[shape.ravel(),s.ravel()*.66,risk*1.65*c['tempo']]
    q['cost']=float(vals@vals)*.63
    return q,vals*np.sqrt(.63)
def run_batch(pool,folder,label,w,basis,c,coeff,anchors,indices):
    check()
    assert set(indices)<=set(c['normal'][:-20]) and all(d['i'] in c['normal'][:-20] for d in anchors)
    assert not set(indices)&{d['i'] for d in anchors}
    cache=folder/(label+'.npz');info=cache.with_suffix('.json');seal=cache.with_suffix('.done')
    mat,inv=np.unique(np.asarray(coeff),axis=0,return_inverse=True);inv=inv.ravel()
    ids=[d['i'] for d in anchors];a,b=len(ids),len(indices);width=a+b
    assert width and width==len(set(ids+indices))
    stamp=dict(params=arr(np.asarray(coeff)),source=c['parent'],ids=ids,extra=indices,spec=hashlib.sha256(jsonstr(c).encode()).hexdigest(),
        directions=[arr(t) for pair in basis for t in pair])
    if seal.exists():
        q=read(seal);assert q['id']==stamp and sha(info)==q['rows'] and sha(cache)==q['data']
        rows=read(info)
        with np.load(cache) as z:
            np.testing.assert_array_equal(z['unique'],mat)
            vec=[v[:n] if n else None for v,n in zip(z['vectors'],z['lengths'],strict=True)]
    else:
        models=[project(w,basis,t) for t in mat]
        # Both task types share the same fixed eight-worker budget.
        closed=[pool.submit(checked_packet,(i,c['frames'],model)) for model in models for i in indices]
        shots=[pool.submit(shot,(d,model,c['weight'])) for model in models for d in anchors]
        out=[]
        for k in range(len(mat)):
            out.extend(t.result() for t in shots[a*k:a*(k+1)])
            out.extend(sustained(*t.result(),c) for t in closed[b*k:b*(k+1)])
        rows=[r for r,v in out];vec=[y for r,y in out]
        sizes=np.array([len(v) if v is not None else 0 for v in vec])
        vectors=np.zeros((len(vec),max(sizes)))
        for i,v in enumerate(vec):
            if v is not None:vectors[i,:len(v)]=v
        compressed(cache,unique=mat,input=coeff,lengths=sizes,vectors=vectors)
        put(info,rows);put(seal,dict(id=stamp,rows=sha(info),data=sha(cache)))
    assert len(rows)==len(vec)==len(mat)*width
    assert all(r['i']==(ids+indices)[i%width] and r['split']=='train' and r['usable']==(vec[i] is not None) for i,r in enumerate(rows))
    packet=list(zip(rows,vec,strict=True))
    return [packet[i*width:(i+1)*width] for i in inv],sum(r['nsub'] for r in rows),sum(r['steps'] for r in rows)
def rank_check(records,c):
    a=grade_test(records,c)
    good=[r for r,y in records[:10] if r['ok'] and .81<=r['speed']<=.99 and abs(r['drift'])<=.2+.014*r['steps']/HZ and r['repeated']==0]
    if good:
        rat=np.median([r['err'] for r in good],0)/P['tol']
        error=float(np.array(c['weights'])@np.maximum(rat-.84,0.))
    else:rat=None;error=80.
    return dict(a,loss=.53*a['loss']+.47*error+.72*(10-len(good))+.45*a['hard'],normal_ratio=rat)
def choose_head(results):
    a=results[0]
    ids=[i for i,r in enumerate(results) if r['hard']<=a['hard'] and r['safe']>=a['safe']-1 and r['eligible']>=a['eligible']-1 and r['recovery']>=a['recovery']-1]
    return min(ids,key=lambda i:results[i]['loss'])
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
        # Fit only after confirming the training starts and their state hashes.
        samples=list(pool.map(serialize_sweep,[(i,378,w,True) for i in build[:12]]))
        assert all(r['split']=='train' and r['hash']==arr(bank('train')['state'][r['i']]) for r,_ in samples)
        seq=[z for r,z in samples if r['ok']]
        ns+=sum(r['nsub'] for r,_ in samples);ctrl+=sum(r['steps'] for r,_ in samples)
        basis,fit,x=inverse_basis(w,c,seq)
        M=action_metric(w,basis,x)
        compressed(dest/'directions.npz',metric=M,**{f'layer{l}_{i}':d for l,v in enumerate(basis) for i,d in enumerate(v)})
        zero=np.zeros(NCOEF)
        for u,v in zip(project(w,basis,zero),w,strict=True):np.testing.assert_array_equal(u,v)
        anchors=list(pool.map(prepare_trial,[(i,path) for i in build[:20]]))
        ns+=sum(q['nsub'] for q in anchors);ctrl+=sum((q['nsub']+23)//24 for q in anchors)
        poses=[d for d in anchors if d['ready']]
        assert all(d['source']==c['parent'] for d in poses)
        def measure_batch(tag,z,short,continuous):
            nonlocal ns,ctrl
            rows,s,k=run_batch(pool,dest,tag,w,basis,c,z,short,continuous)
            ns+=s;ctrl+=k
            return rows
        if poses:
            base=measure_batch('admission',[zero],poses,[])[0]
            poses=[d for d,(r,y) in zip(poses,base,strict=True) if r['usable']]
        # An unusable short clone is never treated as a zero-error case.
        keep=[zero];steps=[];panels=[]
        state=(zero,zero,zero,c['scale'])
        for k in range(c['epochs']):
            if k%c['window']==0:
                trial=[poses[i] for i in rng.choice(len(poses),min(2,len(poses)),replace=False)] if poses else []
                ids=[int(i) for i in rng.choice(build[20:],c['starts']+int(not trial),replace=False)]
                pair=measure_batch(f'panel-{k:03}',[zero,state[0]],trial,ids)
                first,second=map(group_cost,pair)
                revert=second>first+4.
                if revert:state=(zero,zero,zero,c['scale'])
                center=pair[0] if revert else pair[1]
                state=(*state[:3],max(state[3],.65*c['scale']))
                panels.append(dict(step=k,short=[x['i'] for x in trial],ordinary=ids,parent=first,initial=group_cost(center),reverted=revert))
            z,m,d,sd=state
            proposals=scatter(rng,c,k,z,d,m,sd,M)
            assert proposals.shape==(c['count'],NCOEF)
            groups=measure_batch(f'epoch-{k:03}',proposals,trial,ids)
            state,report=transfer_step(state,proposals,groups,center,c)
            if report['selected']>=0:center=groups[report['selected']]
            assert report['loss']<=report['previous'] and group_cost(center)==report['loss']
            steps.append(report)
            if (k+1)%c['window']==0:
                panels[-1]['final']=report['loss']
                if min(np.linalg.norm(a-state[0]) for a in keep)>.005:keep.append(state[0].copy())
            progress(k+1)
        def qualify(label,z,indices,n):
            nonlocal ns,ctrl
            results=list(pool.map(checked_packet,[(i,n,project(w,basis,b)) for b in z for i in indices]))
            ns+=sum(r['nsub'] for r,y in results);ctrl+=sum(r['steps'] for r,y in results)
            assert all(r['split']=='train' and r['i']==indices[j%len(indices)] for j,(r,y) in enumerate(results))
            compressed(dest/(label+'.npz'),coeff=z,wave=np.stack([y if y is not None else np.zeros(816) for r,y in results]))
            return [rank_check(results[j:j+len(indices)],c) for j in range(0,len(results),len(indices))]
        if len(keep)==1:keep.extend(proposals[np.argsort(steps[-1]['costs'])[:3]])
        test=qualify('probe',keep,screen,605)
        choices=sorted(range(1,len(test)),key=lambda i:test[i]['loss'])[:3]
        options=[zero]
        for j in choices:options.extend(keep[j]*a for a in (1.,.65,.31))
        progress(c['epochs']+1)
        results=qualify('validation',options,hold,1110);selected=choose_head(results)
        model=project(w,basis,options[selected])
        compressed(dest/'initial.npz',**{f'p{i}':a for i,a in enumerate(model)})
        proof=list(pool.map(serialize_sweep,[(i,1110,model,str(dest/'heldout'/f'{i:02}.npz')) for i in hold]))
        ns+=sum(r['nsub'] for r in proof);ctrl+=sum(r['steps'] for r in proof)
        for r,u in zip(proof,results[selected]['all'],strict=True):
            assert all(r[k]==u[k] for k in ('speed','drift','clearance','nsub','ok','i'))
        progress(c['epochs']+2)
    result=dict(spec=c,code=c['family'],parent=c['parent'],proposal=sha(dest/'initial.npz'),fit=fit,admitted=len(poses),
        panels=panels,epochs=steps,probe=screen,preliminary=test,checked=hold,validation=results,selected=int(selected),
        physical_steps=ns,control_steps=ctrl,cpu_s=measure()[0]-cpu,wall=time.time()-start,ppo=False)
    put(file,result);return result
def prepare_trial(job):return ready(*job)
class Projection:
    def __init__(self,c,init,folder,workers):
        assert c['mode']=='bare' and c['natural'] and not c['recover'] and c['stride_ticket']==sha('queue/stride.json')
        fresh=not (folder/'latest.pt').exists()
        doc=optimization(folder,init.with_suffix('.npz'),c['stride'])
        super().__init__(c,init,folder,workers)
        if fresh:
            q=folder/'search/initial.npz';assert doc['proposal']==sha(q)
            with self.T.no_grad():
                for tensor,a in zip(self.pi.parameters(),weights(q),strict=True):
                    tensor.copy_(self.T.from_numpy(a.copy()))
            self.save('pre_ppo')
            for old,new in zip(weights(q),weights(folder/'pre_ppo.npz'),strict=True):np.testing.assert_array_equal(old,new)
            put(folder/'initialization.json',dict(parent=c['parent'],pre=sha(q),teacher=False,ppo=False,selected=doc['selected'],optimizer='inherited Adam moments'))
if H=='B':
    class DeepLearner(Projection,it.EnhancedPPO):pass
else:
    import stability as window
    class DeepLearner(Projection,window.PracticePPO):pass
def install_deep():
    it.install();block.PPO=DeepLearner
    if H!='B':ppo.Lane=window.Practice
