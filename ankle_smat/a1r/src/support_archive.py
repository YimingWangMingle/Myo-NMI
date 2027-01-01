"""Search a speed × load-sharing archive on actual trajectories. This archive cannot approve a policy."""
from host_gate import require_worker
require_worker()
from contact_grid import *
def with_cost(v,g,c):
    loss=score_group(g,c)
    out=dict(parameters=np.array(v),loss=loss,summary=summarize(g))
    valid=all(r['ok'] and r['repeated']==0 and r['clearance']>=0. for r,y in g)
    if valid:
        out['residual']=np.hstack([residuals(r,y,c) for r,y in g])/np.sqrt(len(g))
    return out
def cell(x):
    if 'residual' not in x:return None
    s=x['summary']
    if not .51<=s['avg_speed']<=1.15 or s['hard']>0:return None
    return (int(np.floor((s['avg_speed']-.81)/.045)),min(10,int(s['sharing']//5)))
def add(book,x):
    k=cell(x)
    if k is not None and (k not in book or x['loss']<book[k]['loss']):book[k]=x
def frontiers(book):
    pool=list(book.values())
    def key(x):return x['loss']
    k=min(pool,key=key)
    def force(x):
        s=x['summary'];err=s['median']
        v=s['avg_speed']
        return 46.*err[3]+.43*err[1]+2.*abs(s['drift'])+6.*abs(v-.875)+35.*max(0.,.773-v)
    def progressive(x):
        s=x['summary'];v=s['avg_speed']
        return x['loss']-.28*s['sharing']+30.*max(0.,.765-v)
    def motion(x):
        s=x['summary'];v=s['avg_speed']
        return x['loss']+46.*abs(v-.895)+2.*(s['n']-s['safe'])
    def knee(x):
        s=x['summary'];return .38*x['loss']+1.8*s['median'][1]+23.*max(0.,.816-s['avg_speed'])
    return [k,min(pool,key=force),min(pool,key=progressive),min(pool,key=motion),min(pool,key=knee)]
def weighted_steps(leader,data,direction,mode,gen):
    usable=[u for u in data if cell(u) is not None]
    if len(usable)<4:return []
    x=leader['parameters'];z=leader['residual']
    X=np.stack([u['parameters']-x for u in usable])
    Y=np.stack([u['residual']-z for u in usable])
    result=[]
    # Use the measured effect of actual experiments rather than extrapolating a single-foot template.
    for k in (0,1,2,3):
        v=np.ones(310)
        v[:72]=[1.5,1.,2.45,.66][k]
        v[72:144]=[1.,.58,.87,2.35][k]
        v[144:288]=[.6,.43,.35,.71][k]
        v[288:292]=[1.,.59,1.8,.48][k]
        v[292:306]=[1.,.87,.78,.92][k]
        v[-4:]=[1.4,4.8,1.9,1.4][k]
        if mode==3:v[-4:]*=2.
        if k==mode-1:v[:144]*=1.2
        a=np.tile(v,len(z)//310)
        E=Y*a
        R=z*a
        diag=.002+.045*np.sum(E*E,1)+.002*np.sum(X*X,1)
        basis=E@E.T+np.diag(diag)
        coeff=np.linalg.solve(basis,-E@R)
        delta=coeff@X
        delta*=min(1.,2.85/(np.linalg.norm(delta)+1e-8))
        result.extend([delta*.67,delta*1.28,delta*2.15+.21*direction])
    return result
def evolve(take,book,c,rng,g,M,velocity,scale):
    protect=lambda x:cf.restrict(np.clip(x,-3.45,3.45),M,c['radius'])
    keys=frontiers(book)
    mode=[0,1,0,2,3,4,0,1,3,0][g%10]
    leader=keys[mode]
    origin=leader['parameters']
    sigma=scale
    if g%8==0:sigma=max(c['scale']*.8,sigma)
    def run(method,p):
        return [with_cost(v,y,c) for v,y in zip(p,take(method,p),strict=True)]
    # Ten paired experiments. Each leg uses the same muscle indices relative to its own support.
    d=rng.normal(size=(10,K,13))
    for k in range(6):
        mid=(k+g)%K
        mask=np.full(K,.17);mask[mid]=1.75;mask[(mid+1)%K]=.91
        mask[(mid+4)%K]=1.2
        d[k]*=mask[:,None]
    d[1::2]*=.46
    d[7:]*=1.4
    population=protect(origin+sigma*np.vstack([d,-d]).reshape(20,-1))
    group=run('sample',population)
    local=[x for x in book.values() if np.linalg.norm(x['parameters']-origin)>1.e-5]
    local.sort(key=lambda t:np.linalg.norm(t['parameters']-origin))
    steps=weighted_steps(leader,group+local[:13],velocity,mode,g)
    if not steps:
        subset=sorted(group,key=lambda u:u['loss'])[:5]
        vote=np.mean([u['parameters'] for u in subset],0)-origin
        steps=rng.normal(0.,sigma*.34,(12,DIM))+vote[None,:]+.24*velocity
    else:
        if g%3==2 and len(local)>1:
            steps[-1]=.8*(keys[(mode+1)%5]['parameters']-origin)+.3*velocity
    more=protect(origin+np.stack(steps))
    allrows=group+run('predict',more)
    for row in allrows:add(book,row)
    eligible=[u for u in allrows if cell(u) is not None]
    best=min(eligible+[leader],key=lambda r:r['loss'])
    motion=best['parameters']-origin
    index=next((j for j,x in enumerate(allrows) if x is best),-1)
    sigma*=.98 if index>=20 else 1.09 if index>=0 else .78
    vel=velocity*.62+.79*motion
    new=float(np.clip(sigma,.009,c['scale']*1.86))
    elite=frontiers(book)
    record=dict(generation=g,cells=len(book),mode=mode,applied=index,scale=scale,valid=len(eligible),loss=best['loss'],initial=leader['loss'],
         scores=[t['loss'] for t in allrows],summary=elite[0]['summary'],best_cost=elite[0]['loss'])
    return vel,new,record
def trial(tag,gens,seed):
    assert require_worker() in ('A','B') and tag in ('cycle-A-00185','cycle-B-00061')
    path=Path('logs','response-map-'+tag+'-'+str(seed));path.mkdir(exist_ok=True)
    assert not (path/'summary.json').exists()
    source=Path('servers',tag[6],'output/candidates',tag,'latest.npz')
    assert read('logs/'+tag[6]+'-candidates-'+tag+'-sync.json')['files']['latest.npz']==sha(source)
    w=weights(source)
    v=read('queue/stride.json')['normal']
    rng=np.random.default_rng(seed)
    spec=dict(split='train',mode='bare',trainable='human',signals=foot_reference(),guard=.21,shift=.0,ridge_fit=.00025,radius=.335,
       scale=.092,weights=[.27,1.95,.43,2.76,1.25,.85,.9],seed=seed,parent=sha(source),steps=gens)
    pick=v[:13];checkpoints=v[13:21];bench=v[21:27]
    assert len(set(pick+checkpoints+bench))==27
    total=0;check()
    with concurrent.futures.ProcessPoolExecutor(6,mp_context=multiprocessing.get_context('fork'),initializer=init_worker) as pool:
        build_rows=list(pool.map(serialize_sweep,[(i,350,w,True) for i in pick]))
        seq=[x for r,x in build_rows if r['ok']]
        total+=sum(r['nsub'] for r,x in build_rows)
        b,fit,x=recruitment(w,seq,spec);M=cf.sensitivity(w,x,lambda z:apply(w,b,z),DIM)
        compressed(path/'directions.npz',b=b,metric=M)
        for t,k in zip(w,apply(w,b,np.zeros(DIM)),strict=True):np.testing.assert_array_equal(t,k)
        def simulate_group(label,z,ids,n):
            nonlocal total
            table=path/label;data=table.with_suffix('.npz');log=table.with_suffix('.json')
            req=[(i,n,apply(w,b,coef)) for coef in z for i in ids]
            stamp=dict(z=arr(z),ids=ids,n=n,actor=sha(source),basis=arr(b),code=sha('src/support_archive.py'),metric=sha('src/contact_grid.py'))
            if log.exists():
                prev=read(log)
                assert prev['source']==stamp and sha(data)==prev['archive']
                with np.load(data) as m:
                    jobs=[(r,u if r['ok'] else None) for r,u in zip(prev['rows'],m['contact'],strict=True)]
            else:
                jobs=list(pool.map(sample,req))
                compressed(data,parameters=z,contact=[u if u is not None else np.zeros((2,9,18)) for r,u in jobs])
                put(log,dict(rows=[r for r,u in jobs],archive=sha(data),source=stamp))
            total+=sum(r['nsub'] for r,u in jobs)
            for j,(r,u) in enumerate(jobs):assert r['i']==ids[j%len(ids)] and r['split']=='train'
            return [jobs[i:i+len(ids)] for i in range(0,len(jobs),len(ids))]
        zero=np.zeros(DIM)
        raw=simulate_group('preflight',zero[None,:],checkpoints,291)[0]
        use=[r['i'] for r,y in raw if good(r)]
        viable=[r['i'] for r,y in raw if r['ok'] and not r['repeated'] and r['i'] not in use]
        ids=(use+viable)[:2];assert len(ids)==2
        start=with_cost(zero,[x for x in raw if x[0]['i'] in ids],spec)
        history=[];book={};add(book,start);vel=zero;scale=spec['scale']
        assert len(book)
        print(tag,'initial',ids,round(start['loss'],3),start['summary'],flush=True)
        keep=[zero]
        def take(method,z):return simulate_group(f'{method}-{g:03}',z,ids,291)
        for g in range(gens):
            check();vel,scale,r=evolve(take,book,spec,rng,g,M,vel,scale)
            history.append(r)
            if (g+1)%8==0:
                elite=frontiers(book)
                for candidate in elite:
                    z=candidate['parameters']
                    if min(np.linalg.norm(k-z) for k in keep)>.028:keep.append(z.copy())
                top=elite[0]['summary'];print(tag,g+1,r['cells'],round(r['best_cost'],3),np.round([top['avg_speed'],top['sharing'],top['median'][1],top['median'][3]],4),flush=True)
                put(path/'progress.json',dict(generation=g+1,best=top,physical=total))
        def assess(z):
            result=simulate_group('confirm',np.stack(z),bench,650)
            return [dict(summary=summarize(rows),loss=score_group(rows,spec)) for rows in result]
        confirm=assess(keep)
        put(path/'summary.json',dict(tag=tag,settings=spec,split='train',fit=fit,model=sha(source),history=history,physical=total,ppo=False,ids=ids,
            pool=pick,admission=checkpoints,check=bench,confirmed=confirm,chosen=arr(np.stack(keep)),source=sha('src/support_archive.py'),
            metric=sha('src/contact_grid.py'),signals=sha('src/share_window.py'),directions=sha(path/'directions.npz')))
        print(tag,'complete',total,len(keep),np.round([s['loss'] for s in confirm],2),flush=True)
if __name__=='__main__':
    for j,tag in enumerate(['cycle-A-00185','cycle-B-00061']):trial(tag,96,1043+j)
