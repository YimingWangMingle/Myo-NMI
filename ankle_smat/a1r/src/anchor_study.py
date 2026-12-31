"""Second-stage refinement of a *single* unused training proposal. No trial selection from a development reset."""
from alternative import *
import stance_study as active
from functools import partial
SUSTAINED=[
  (2,.63,6,21),(6,.62,8,21),(10,.49,10,22),(11,.60,6,22),
  (1,1.15,10,22),(5,.80,5,19),(0,.52,7,22),(4,.88,6,21),
  (1,.89,-7,4),(2,.37,-8,2),(6,.27,-8,3),(5,.68,-4,3)]
def pick_sources(rows,root):
    # The original development scores do not rank the discarded proposals.
    candidates=[]
    by_actor={r['sha']:r['candidate'] for r in rows}
    for r in rows:
        if not r['change'].startswith('stance_'):continue
        src=root/r['candidate']/'search';summary=src/'summary.json'
        v=read(summary)
        choices=ranking(v)
        if not choices:continue
        a=choices[0]
        candidates.append(dict(source=r['candidate'],parent=by_actor[v['parent']],summary=sha(summary),selection=a,
                checks=sha(src/'validation.complete'),origin=v['parent'],approved_for_evaluation=False))
    return sorted(candidates,key=lambda x:x['selection']['cost'])
def recover(src,parent,origin):
    assert origin['approved_for_evaluation'] is False
    assert sha(src/'summary.json')==origin['summary'] and sha(src/'validation.complete')==origin['checks']
    assert sha(parent)==origin['origin']
    a=ranking(read(src/'summary.json'))[0]
    assert a['index']==origin['selection']['index'] and abs(a['cost']-origin['selection']['cost'])<1.e-8
    return restore_candidate(src,a['index'],parent)
def plan_branch(path,v,j,seed,origin):
    c=active.plan_stance(path,v,j,seed)
    k=j%4
    c.update(ancestor=origin,method_detail='one training alternative, independent actor-space refinement',
        filter_source=sha('src/alternative.py'),stage2=sha('src/anchor_study.py'),focus=['balance','impulse','duration','velocity'][k],
        radius=[.128,.157,.194,.112][k],epochs=[26,32,29,26][k],scale=[.078,.114,.096,.067][k],knots=1+j%3,
        regularization=[1.4,.38,.85,.25,.14][j%5],gain=[2.15,1.9,4.1,2.7][k],refine=[1.9,1.06,1.25,2.4][k],
        weights=[[.12,2.45,.16,2.4,.52,.47,.63],[.13,1.66,.17,3.53,.72,.35,.49],[.12,3.,.15,2.1,.27,.19,.32],[.16,2.1,.27,2.38,1.23,.47,.66]][k])
    if origin:
        assert origin['origin']==c['parent']
    return c
def validate_branch(c):
    active.validate_stance(c)
    assert c['filter_source']==sha('src/alternative.py') and c['stage2']==sha('src/anchor_study.py')
    assert c['refine']>0 and c['mode']=='bare' and c['trainable']=='human'
    if c['ancestor']:
        a=c['ancestor']
        assert a['origin']==c['parent'] and not a['approved_for_evaluation']
        assert a['source'].startswith('cycle-') and Path(a['source']).name==a['source']
def sample(rng,m,gen,mu,cov,top,d,c,M):
    if gen>0:return active.population(rng,m,gen,mu,cov,top,d,c,M)
    x=active.templates().copy()
    x[1:25]*=.38
    x[25:31]*=.51
    for j in range(6):
        x[31+j]=0.;x[31+j,[15,16,17,21,24,25][j]]=[.56,.43,.51,.42,.17,-.18][j]
    x[37:]*=.31
    return cohort.restrict(x,M,c['radius'])
def cost(r,y,c):
    val=active.objective(r,y,c)
    if not r['ok']:return val
    x=y[:808].reshape(2,4,101)
    # Avoid losing the early bend gained by the initialization when correcting the end of stance.
    excess=np.sqrt(np.mean(x[:,1,17:44]**2,1)).max()
    return float(min(61.,val+1.03*excess+c['refine']*(abs(r['drift'])+6.*abs(r['speed']-.9))))
def install_branch():
    active.configure_stance()
    cohort.loss_one=cost
def rank_branch(rows,c,count):
    a=active.rank(rows,c,count)
    # Final ranking uses enough independent normal starts to score the waveform of a motion.
    normal=[r for r,y in rows[:count] if r['ok'] and r.get('release')]
    if len(normal)>=5:
        g=np.array([[r['err'][1],r['err'][3],r['release']['locked'],abs(r['speed']-.9),abs(r['drift'])] for r in normal]).mean(0)
        penalty=float(g@[.38,6.,2.1,8.,1.3]+1.12*(count-len(normal)))
    else:penalty=35.
    return dict(a,loss=.58*a['loss']+penalty,eligible=len(normal))
def select_branch(values,c):
    origin=values[0]
    def loss(v):
        return v['loss']+.63*v['hard']+.76*(10-v['safe'])+.16*(8-v['recovery'])
    relevant=[i for i,w in enumerate(values) if w['hard']<=origin['hard']+int(c['guard']=='shape') and w['safe']>=origin['safe']-1 and w['eligible']>=origin['eligible']-1]
    return min(relevant,key=lambda i:loss(values[i]))
def fit_branch(w,c,seq):
    previous=stance.LONG
    try:
        stance.LONG=SUSTAINED
        return stance.fit_long(w,c['knots'],seq,guard=c['regularization'])
    finally:stance.LONG=previous
def choose_initial(w,c,path,src):
    if not c['ancestor']:return w
    u=recover(src,path,c['ancestor'])
    for a,b in zip(w[:4],u[:4],strict=True):np.testing.assert_array_equal(a,b)
    return u

def refine_search(folder,path,c):
    validate_branch(c);check()
    assert c['parent']==sha(path) and H in ('A','B')
    dest=folder/'search';dest.mkdir(exist_ok=True)
    if (dest/'summary.json').exists():
        old=read(dest/'summary.json');assert old['spec']==c and old['proposal']==sha(dest/'initial.npz');return
    root=OUT/'candidates'
    source=root/c['ancestor']['source']/'search' if c['ancestor'] else None
    w=choose_initial(weights(path),c,path,source)
    compressed(dest/'source-actor.npz',**{f'p{j}':a for j,a in enumerate(w)})
    rng=np.random.default_rng(c['seed'])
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
        samples=list(pool.map(serialize_sweep,[(i,350,w,True) for i in build[:12]]));account(samples)
        seq=[u for r,u in samples if r['ok']]
        beta,fit=fit_branch(w,c,seq)
        def net(coeff):return stance.net(w,beta,coeff)
        dim=len(LABELS)
        mat=cohort.sensitivity(w,np.vstack([d['obs'][::3] for d in seq]),net,dim)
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
                data=list(pool.map(checked_packet,[(i,t,net(x)) for x in a for i in indices]))
                compressed(cache,input=z,coeff=a,ids=indices,basis=beta,wave=np.stack([v if r['ok'] else np.zeros(816) for r,v in data]))
                put(report,[r for r,v in data]);put(seal,dict(archive=sha(cache),rows=sha(report)))
            assert len(data)==len(a)*num and all(r['split']=='train' and r['i']==indices[j%num] and r['limit']==t for j,(r,v) in enumerate(data))
            account(data)
            return [data[k*num+l] for k in inv for l in range(num)]
        mu=np.zeros(dim);top=mu.copy();d=mu.copy();pc=mu.copy()
        cov=np.eye(dim)*c['scale']**2
        hist=[];archive=[]
        for it in range(c['epochs']):
            z=sample(rng,c['population'],it,mu,cov,top,d,c,mat)
            tail=it>=.62*c['epochs']
            ids=[int(i) for i in rng.choice(build,3 if tail else 2,replace=False)]
            data=collect(f'epoch-{it:03}',z,ids,305 if tail else 245)
            mu,cov,pc,top,d,diag=active.evolve(z,data,mu,cov,pc,c,it)
            hist.append(dict(episode=ids,first=diag['likelihood'][0],winner=diag['likelihood'][diag['idx']], **diag))
            if np.linalg.norm(top)>1.e-8:archive.append((hist[-1]['winner'],top.copy()))
            progress(it+1)
        finalists=[np.zeros(dim)]
        for x in [top,cohort.restrict(mu[None,:],mat,c['radius'])[0]]+[a for _,a in sorted(archive,key=lambda u:u[0])]:
            if len(finalists)==10:break
            if min(np.linalg.norm(x-y) for y in finalists)>.025:finalists.append(x)
        if len(finalists)<2:finalists.extend(sample(rng,40,0,mu,cov,top,d,c,mat)[1:5])
        probe=collect('probe',np.array(finalists),screen,500);u=len(screen)
        first=[rank_branch(probe[j:j+u],c,10) for j in range(0,len(probe),u)]
        best=sorted(range(1,len(first)),key=lambda i:first[i]['loss']+.48*first[i]['hard']+.55*(10-first[i]['safe']))[:3]
        candidates=[np.zeros(dim)]
        for i in best:candidates.extend(finalists[i]*a for a in [1.,.62,.28])
        progress(c['epochs']+1)
        data=collect('validation',np.array(candidates),held,1020);u=len(held)
        valid=[rank_branch(data[j:j+u],c,10) for j in range(0,len(data),u)]
        idx=select_branch(valid,c);actor0=net(candidates[idx])
        compressed(dest/'initial.npz',**{f'p{j}':a for j,a in enumerate(actor0)})
        proof=list(pool.map(serialize_sweep,[(i,1020,actor0,str(dest/'heldout'/f'{i:02}.npz')) for i in held]));account([(r,None) for r in proof])
        for r,v in zip(proof,valid[idx]['all'],strict=True):
            assert all(r[g]==v[g] for g in ('i','speed','drift','clearance','nsub','ok'))
        progress(c['epochs']+2)
    put(dest/'summary.json',dict(parent=c['parent'],spec=c,proposal=sha(dest/'initial.npz'),stats=fit,epochs=hist,preliminary=first,probe=screen,
       checked=held,validation=valid,selected=int(idx),physical_steps=nsub,control_steps=ticks,cpu_s=measure()[0]-cpu,wall=time.time()-start,code=c['stage2'],initial_source=sha(dest/'source-actor.npz'),ppo=False))
