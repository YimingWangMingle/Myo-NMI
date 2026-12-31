"""Repeated cohorts make improvements comparable; change the panel every six rounds."""
from feedback_field import *
def grade_test(rows,c):
    regular=rows[:10];other=rows[10:]
    def safe(r):return r['ok'] and not r['repeated'] and .81<=r['speed']<=.99 and abs(r['drift'])<=.2+.014*r['steps']/HZ
    num=sum(safe(r) for r,y in regular)
    hard=sum(r['clearance']<-1.e-8 for r,y in rows)
    recover=sum(safe(r) for r,y in other)
    ok=[(r,y) for r,y in regular if r['ok']]
    quality=rank_panel(ok,c) if ok else 100.
    loss=quality+2.7*(10-len(ok))+.84*(10-num)+.63*hard+.21*(len(other)-recover)
    return dict(safe=int(num),hard=int(hard),recovery=int(recover),eligible=len(ok),shape=float(quality),loss=float(loss),all=[r for r,y in rows])
def pick_test(rows,c):
    base=rows[0]
    allowed=[i for i,r in enumerate(rows) if r['eligible']>=base['eligible']-1 and r['hard']<=base['hard']+1 and r['safe']>=base['safe']-2]
    return min(allowed,key=lambda i:rows[i]['loss'])
def gather(pool,dest,tag,beta,w,z,ids,t):
    check()
    cache=dest/(tag+'.npz');report=cache.with_suffix('.json');seal=cache.with_suffix('.complete')
    a,inv=np.unique(z,axis=0,return_inverse=True);inv=inv.ravel();num=len(ids)
    assert set(ids)<=set(read('queue/stride.json')['legal']) and len(ids)==len(set(ids))
    if seal.exists():
        s=read(seal)
        assert sha(cache)==s['archive'] and sha(report)==s['rows']
        with np.load(cache) as f:
            for k,x in [('input',z),('coeff',a),('ids',ids),('basis',beta)]:np.testing.assert_array_equal(f[k],x)
            raw=f['wave']
        data=[(r,u if r['ok'] else None) for r,u in zip(read(report),raw,strict=True)]
    else:
        jobs=[(i,t,corrected_actor(w,beta,x)) for x in a for i in ids]
        data=list(pool.map(checked_packet,jobs))
        compressed(cache,input=z,coeff=a,ids=ids,basis=beta,wave=np.stack([v if r['ok'] else np.zeros(816) for r,v in data]))
        put(report,[r for r,y in data]);put(seal,dict(archive=sha(cache),rows=sha(report)))
    assert len(data)==len(a)*num and all(r['split']=='train' and r['i']==ids[j%num] and r['limit']==t for j,(r,v) in enumerate(data))
    return [data[i*num:i*num+num] for i in inv],sum(r['nsub'] for r,y in data),sum(r['steps'] for r,y in data)
def fit_setup(pool,ids,w,c,dest):
    samples=list(pool.map(serialize_sweep,[(i,362,w,True) for i in ids]))
    seq=[u for r,u in samples if r['ok']]
    assert len(seq)>=1 and all(r['split']=='train' for r,u in samples)
    beta,fit=build_field(w,c,seq)
    def apply(x):return corrected_actor(w,beta,x)
    M=cohort.sensitivity(w,np.vstack([d['obs'][::4] for d in seq]),apply,WIDTH)
    assert np.linalg.eigvalsh(M).min()>0
    compressed(dest/'directions.npz',beta=beta,metric=M)
    return beta,M,fit,sum(r['nsub'] for r,y in samples),sum(r['steps'] for r,y in samples)
def choose_panel(rng,build,seen):
    while True:
        ids=[int(i) for i in rng.choice(build,3,replace=False)]
        code=tuple(sorted(ids))
        if code not in seen:
            seen.add(code);return ids
def run_search(folder,path,c):
    validate_field(c);check()
    assert c['parent']==sha(path) and H in ('A','B')
    dest=folder/'search';dest.mkdir(exist_ok=True)
    if (dest/'summary.json').exists():
        old=read(dest/'summary.json')
        assert old['spec']==c and old['proposal']==sha(dest/'initial.npz') and old['code']==sha('src/consistent_study.py')
        return
    w=weights(path)
    rng=np.random.default_rng(c['seed'])
    start=time.time();cpu=measure()[0]
    def progress(k):
        put(LOG/'stride.json',dict(name=folder.name,epoch=k,epochs=c['epochs']+2,ticks=ticks,physical=nsub,updated=time.time()))
    build=c['normal'][:-20];screen=c['normal'][-20:-10]+c['hard'][:4];held=c['normal'][-10:]+c['hard'][4:]
    assert len(set(build+screen+held))==89
    with concurrent.futures.ProcessPoolExecutor(8,mp_context=multiprocessing.get_context('fork'),initializer=init_worker) as pool:
        beta,M,fit,nsub,ticks=fit_setup(pool,build[:12],w,c,dest)
        def collect(tag,z,ids,t):
            nonlocal nsub,ticks
            data,b,a=gather(pool,dest,tag,beta,w,np.asarray(z),ids,t);nsub+=b;ticks+=a
            return data
        dim=WIDTH;zero=np.zeros(dim)
        state=dict(top=zero,direction=zero,momentum=zero,scale=c['scale'])
        hist=[];shortlist=[zero];panels=[];seen=set()
        for it in range(c['epochs']):
            if it%c['cycle_window']==0:
                ids=choose_panel(rng,build,seen)
                horizon=328 if it<c['epochs']//2 else 411
                # Compare incumbent to the original on this panel. The old candidate still enters the external screen.
                pair=collect(f'panel-{it:03}',[zero,state['top']],ids,horizon)
                ref,leader=[rank_panel(rows,c) for rows in pair]
                rescue=leader>ref+6. and sum(r['ok'] for r,y in pair[1])<sum(r['ok'] for r,y in pair[0])
                if rescue:state=dict(top=zero,direction=zero,momentum=zero,scale=c['scale'])
                state['scale']=max(state['scale'],c['scale']*.61)
                center=pair[0] if rescue else pair[1]
                panels.append(dict(start=it,episode=ids,initial=rank_panel(center,c),parent=ref,incumbent=leader,reverted=rescue))
            z=probes(rng,state,it,c,M)
            assert z.shape==(c['count'],dim)
            groups=collect(f'epoch-{it:03}',z,ids,horizon)
            state,detail=advance_field(state,it,z,groups,center,c)
            if detail['accepted']:center=groups[detail['idx']]
            assert detail['winner']<=detail['first']+1.e-9 and abs(rank_panel(center,c)-detail['winner'])<=1.e-9
            hist.append(dict(episode=ids,**detail))
            if (it+1)%c['cycle_window']==0:
                panels[-1].update(final=detail['winner'])
                if min(np.linalg.norm(state['top']-x) for x in shortlist)>.008:shortlist.append(state['top'].copy())
            progress(it+1)
        if len(shortlist)==1:
            shortlist.extend(cohort.restrict(np.pad(direct()[[1,16,31,34]]*.43,((0,0),(0,WIDTH-28))),M,c['radius']))
        preliminary=collect('probe',shortlist,screen,590)
        first=[grade_test(rows,c) for rows in preliminary]
        best=sorted(range(1,len(first)),key=lambda i:first[i]['loss'])[:3]
        finalists=[zero]
        for i in best:finalists.extend(shortlist[i]*a for a in (1.,.72,.42))
        progress(c['epochs']+1)
        rows=collect('validation',finalists,held,1120)
        valid=[grade_test(t,c) for t in rows]
        idx=pick_test(valid,c);actor0=corrected_actor(w,beta,finalists[idx])
        compressed(dest/'initial.npz',**{f'p{j}':a for j,a in enumerate(actor0)})
        proof=list(pool.map(serialize_sweep,[(i,1120,actor0,str(dest/'heldout'/f'{i:02}.npz')) for i in held]))
        nsub+=sum(r['nsub'] for r in proof);ticks+=sum(r['steps'] for r in proof)
        for r,v in zip(proof,valid[idx]['all'],strict=True):
            assert all(r[g]==v[g] for g in ('i','speed','drift','clearance','nsub','ok'))
        progress(c['epochs']+2)
    put(dest/'summary.json',dict(parent=c['parent'],spec=c,proposal=sha(dest/'initial.npz'),stats=fit,epochs=hist,preliminary=first,probe=screen,
       checked=held,validation=valid,selected=int(idx),physical_steps=nsub,control_steps=ticks,cpu_s=measure()[0]-cpu,wall=time.time()-start,code=c['family'],panels=panels,ppo=False))
