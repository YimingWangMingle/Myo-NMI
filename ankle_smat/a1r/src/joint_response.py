"""Use both original resets and three-contact branches from training states for every proposed human policy."""
from host_gate import require_worker
require_worker()
from three_strikes import *
def response_basis(w,seq,c):
    b,details,x=fit_basis(w,seq,c)
    # Keep the same measured lateral-position and lateral-speed inputs. Limit the change in how the policy responds to them.
    F=features_early(w,x)
    first=np.tanh(x@w[0].T+w[1]);second=F[:,:128]
    influence=[]
    for k in (65,66):
        J=((1.-first**2)*w[0][:,k])@w[2].T*(1.-second**2)
        influence.append(np.column_stack((J,np.zeros(len(J)))))
    cov=F.T@F/len(F)+np.eye(129)*.00009
    G=sum(u.T@u for u in influence)/len(F)
    operator=np.linalg.solve(cov+c['steer']*G,cov)
    beta=(b.reshape(-1,129)@operator.T).reshape(b.shape)
    def size(t,A):return np.sqrt(np.mean(np.einsum('ij,jk,ik->i',t.reshape(-1,129),A,t.reshape(-1,129))))
    details.update(side_old=size(b,G),side_new=size(beta,G),retained=size(beta,cov)/size(b,cov))
    assert details['side_new']<=details['side_old']+1.e-7
    return beta,details,x
def joint_error(group,c):
    branch=group[:2];roll=group[2:]
    assert len(roll)==2 and all(r['split']=='train' for r,y in group)
    bad=sum(not r['valid'] for r,y in branch)+sum(not r['ok'] or r['repeated']!=0 or r['clearance']<0. for r,y in roll)
    if bad:return 99.+bad+sum(group_cost([p])*.03 for p in branch)+.03*score_group(roll,c),None
    local=np.concatenate([x for _,x in branch])
    coarse=np.concatenate([residuals(r,x,c)*np.r_[np.full(72,1.4),np.ones(216),np.full(4,.72),
        np.tile([.6,1.52,.8,1.53,1.2,1.,1.],2),[2.6,2.7,2.8,1.45]] for r,x in roll])
    e=np.r_[c['micro']*local,coarse]
    # A large loss on the full walk cannot be paid for by a softer first contact.
    motion=sum(21.*max(0.,abs(r['speed']-.9)-.076)+18.*max(0.,abs(r['end_speed']-.9)-.11)
        +11.*max(0.,abs(r['drift'])-.17)+1.3*abs(r['end_drift'])+65.*max(0.,.02-r['clearance']) for r,x in roll)
    loss=float(.56*np.linalg.norm(e)+.24*score_group(roll,c)+motion)
    return loss,e
def evaluate_group(pool,name,z,points,ordinary,w,beta,ref,c,dest):
    assert len(points)==len(ordinary)==2 and len({d['i'] for d in points}|set(ordinary))==4
    assert all(d['admitted'] and d['split']=='train' and d['legal']==arr(bank('train')['state'][d['i']]) for d in points)
    assert len({d['side'] for d in points})==2
    ids=[d['i'] for d in points]+list(ordinary)
    assert set(ids)<=set(c['normal'][:-20])
    assert hashlib.sha256(np.ascontiguousarray(ref).tobytes()).hexdigest()==c['target']
    data=dest/(name+'.npz');record=data.with_suffix('.json');z=np.stack(z)
    spec=dict(plan=hashlib.sha256(jsonstr(c).encode()).hexdigest(),directions=arr(beta),params=arr(z),ids=ids,
        state=[arr(d['snapshot'][0]) for d in points])
    if record.exists():
        t=read(record)
        assert t['spec']==spec and t['raw']==sha(data)
        with np.load(data) as p:
            branch=p['native'];roll=p['exchange'];np.testing.assert_array_equal(z,p['coeff'])
        rows=t['rows']
    else:
        values=[apply(w,beta,v) for v in z]
        queue=[]
        for model in values:
            queue.extend([pool.submit(match,(d,model,ref,112)) for d in points])
            queue.extend([pool.submit(sample,(i,c['frames'],model)) for i in ordinary])
        packets=[job.result() for job in queue]
        rows=[r for r,x in packets]
        branch=[x if x is not None else np.zeros(257) for i,(r,x) in enumerate(packets) if i%4<2]
        roll=[x if x is not None else np.zeros((2,9,18)) for i,(r,x) in enumerate(packets) if i%4>=2]
        compressed(data,native=branch,exchange=roll,coeff=z)
        put(record,dict(spec=spec,raw=sha(data),rows=rows))
    results=[];ns=ctl=0
    for k,coef in enumerate(z):
        q=rows[k*4:k*4+4];assert [s['i'] for s in q]==ids
        for j,s in enumerate(q):
            assert s['hash']==arr(bank('train')['state'][s['i']])
            ns+=s['sub' if j<2 else 'nsub'];ctl+=s['ticks' if j<2 else 'steps']
        g=[(r,branch[2*k+j] if r['valid'] else None) for j,r in enumerate(q[:2])]
        g.extend([(r,roll[2*k+j] if r['ok'] else None) for j,r in enumerate(q[2:])])
        loss,error=joint_error(g,c)
        results.append(dict(value=loss,residual=error,coeff=coef,real=summarize(g[2:]),hit=probe_energy(k,g[:2])))
    return results,ns,ctl
def predict(x,tests,velocity,scale,rng):
    usable=[q for q in tests if q['residual'] is not None]
    if len(usable)<5 or x['residual'] is None:
        top=sorted(tests,key=lambda k:k['value'])[:4]
        return np.mean([r['coeff'] for r in top],0)+rng.normal(size=(8,DIM))*scale*.5
    V=np.stack([t['coeff']-x['coeff'] for t in usable])
    W=np.stack([t['residual']-x['residual'] for t in usable])
    d=x['residual']
    assert d.shape==(2*257+2*310,)
    options=[]
    for i in range(4):
        wt=np.ones(len(d))
        wt[:514]*=[1.,1.75,.53,.94][i]
        tail=wt[514:].reshape(2,-1)
        tail[:,-4:]*=[1.,1.2,2.,1.5][i]
        tail[:,:72]*=[1.,.93,1.2,2.1][i]
        if i==2:tail[:,72:144]*=2.6
        J=W*wt
        N=J@J.T
        reg=.022+.13*np.diag(N)+.015*np.sum(V*V,1)
        move=np.linalg.solve(N+np.diag(reg),-J@(d*wt))@V
        move*=min(1.,2.25/(np.linalg.norm(move)+1.e-8))
        options.extend([.83*move,1.72*move+.165*velocity])
    return x['coeff']+np.stack(options)
def step_search(take,elite,rng,g,M,vel,scale,c):
    u=vary(rng,g,scale,elite['coeff'],vel,M,c)
    rows=take('plus',u)
    v=cf.restrict(np.clip(predict(elite,rows,vel,scale,rng),-3.,3.),M,c['radius'])
    tests=rows+take('fit',v)
    j=int(np.argmin([p['value'] for p in tests]))
    candidate=tests[j]
    if candidate['value']<elite['value'] and candidate['residual'] is not None:
        vel=.63*vel+.72*(candidate['coeff']-elite['coeff'])
        scale*=1.065 if j<24 else .989
        best=candidate
    else:
        vel=.61*vel;scale*=.814;best=elite;j=-1
    cost=dict(applied=j,valid=sum(p['residual'] is not None for p in tests),start=elite['value'],best=best['value'],
            support=best['real'],landing=best['hit'],scores=[p['value'] for p in tests],scale=scale)
    return best,vel,float(np.clip(scale,.009,.15)),cost
def panels(anchors,controls,rng,n):
    sides=[[x for x in anchors if x['side']==j] for j in [0,1]]
    assert all(sides)
    for k in range(n):
        if k%min(map(len,sides))==0:
            for s in sides:rng.shuffle(s)
        pair=[s[k%len(s)] for s in sides]
        ordinary=[i for i in controls if i not in [t['i'] for t in pair]]
        rng.shuffle(ordinary)
        yield pair,ordinary[:2]
def inner(pool,dest,c,w,beta,M,anchors,control,ref,beat):
    rng=np.random.default_rng(c['seed'])
    zero=np.zeros(DIM);keep=[zero];carry=[zero];scores=[];choices=[]
    for j,(pair,ids) in enumerate(panels(anchors,control,rng,c['epochs']//c['window'])):
        def query(key,z):
            out,ns,n=evaluate_group(pool,key,z,pair,ids,w,beta,ref,c,dest)
            beat(ns,n,None)
            return out
        first=query(f'start-{j:02d}',carry)
        selected=min(range(len(first)),key=lambda k:first[k]['value'])
        elite=first[selected]
        scale=c['step'];velocity=zero
        for i in range(c['window']):
            check()
            k=j*c['window']+i
            elite,velocity,scale,record=step_search(lambda mode,z:query(f'{mode}-{k:03d}',z),elite,rng,i,M,velocity,scale,c)
            scores.append(record);beat(0,0,k+1)
        picks=unique([zero,elite['coeff']]+[x['coeff'] for x in sorted(first,key=lambda t:t['value'])[:3]])
        keep=unique(keep+picks)
        carry=picks
        choices.append(dict(batch=j,step=j*c['window'],starts=ids,branch=[v['i'] for v in pair],
            parent=first[0]['value'],selected=selected,entry=first[selected]['value'],exit=elite['value'],active=elite['residual'] is not None))
        print(c.get('actor'),j,ids,round(first[0]['value'],3),round(elite['value'],3),elite['real']['safe'],elite['hit'][1],flush=True)
    return keep,scores,choices
def filter_inputs(docs,base,trial):
    return [p for p,(r,x) in zip(docs,base,strict=True) if r['valid']],[r['i'] for r,y in trial if good(r)]
def investigate(pool,tag,j):
    assert require_worker() in ('A','B') and tag in ('cycle-B-00067','cycle-A-00185')
    p=Path('work/migration-input',tag,'latest.npz')
    assert sha(p)==read(Path('work/migration-input',tag,'receipt.json'))['files']['latest.npz']
    w=weights(p);v=read('queue/stride.json');a=v['normal'];ref=templates()
    c=settings(p,v,j,67183+j)
    c.update(actor=tag,source=sha('src/joint_response.py'),micro=.98,epochs=64,window=8,
             step=.082,steer=.12,radius=.234,frames=284,normal=a,target=arr(ref),triple=sha('src/three_strikes.py'))
    dest=Path('logs','joint-motion-'+tag);dest.mkdir(exist_ok=True)
    if (dest/'summary.json').exists():
        assert read(dest/'summary.json')['settings']==c
        return
    t=time.time();total=n=0
    def beat(ns,steps,k):
        nonlocal total,n
        total+=ns;n+=steps
        if k:put(dest/'progress.json',dict(generation=k,at=time.time(),physical=total,control=n))
    build=a[:14];bench=a[14:24];starts=a[27:45]
    assert len(set(build+bench+starts))==42 and set(build+bench+starts).isdisjoint(a[-20:])
    jobs=list(pool.map(serialize_sweep,[(i,365,w,True) for i in build]))
    beat(sum(r['nsub'] for r,y in jobs),sum(r['steps'] for r,y in jobs),None)
    beta,fit,X=response_basis(w,[x for r,x in jobs if r['ok']],c)
    M=cf.sensitivity(w,X,lambda z:apply(w,beta,z),DIM)
    f=dest/'basis.npz'
    if not f.exists():compressed(f,basis=beta,metric=M)
    with np.load(f) as z:
        np.testing.assert_array_equal(z['basis'],beta)
        np.testing.assert_array_equal(z['metric'],M)
    capture0=capture(pool,w,starts)
    docs=[d for d in capture0 if d['admitted']]
    base=list(pool.map(match,[(d,w,ref,112) for d in docs]))
    test=list(pool.map(sample,[(i,c['frames'],w) for i in build]))
    beat(sum(d['steps'] for d in capture0)+sum(r['sub'] for r,y in base)+sum(r['nsub'] for r,y in test),
         sum(d['steps']//24 for d in capture0)+sum(r['ticks'] for r,y in base)+sum(r['steps'] for r,y in test),None)
    anchors,controls=filter_inputs(docs,base,test)
    print(tag,'anchors',len(anchors),'ordinary',len(controls),'feedback',fit['side_old'],fit['side_new'],flush=True)
    assert len(controls)>=3
    keep,history,pan=inner(pool,dest,c,w,beta,M,anchors,controls,ref,beat)
    params=unique(keep+[g*z for z in keep[1:] for g in [.44,.76]])
    def verify(z,frames):
        req=[(i,frames,apply(w,beta,s)) for s in z for i in bench]
        out=list(pool.map(sample,req))
        assert all(r['split']=='train' and r['i']==bench[k%10] for k,(r,x) in enumerate(out))
        beat(sum(r['nsub'] for r,x in out),sum(r['steps'] for r,x in out),None)
        compressed(dest/f'check-{frames}.npz',parameters=z,contacts=[y if y is not None else np.zeros((2,9,18)) for r,y in out])
        return [dict(index=j,stats=summarize(g),value=score_group(g,c),raw=[r for r,y in g]) for j in range(len(z)) if (g:=out[j*10:j*10+10])]
    short=verify(params,686)
    eligible=[r for r in short[1:] if r['stats']['hard']==0 and r['stats']['valid']>=8 and r['stats']['safe']>=short[0]['stats']['safe']-1]
    ids=[0]+[r['index'] for r in sorted(eligible,key=lambda r:r['value'])[:5]]
    long=verify([params[k] for k in ids],1500)
    print(tag,'completed',total,len(params),ids,[(q['stats']['safe'],q['stats']['hard'],round(q['value'],3)) for q in long],flush=True)
    put(dest/'summary.json',dict(settings=c,source=c['source'],split='train',build=build,bench=bench,starts=starts,events=[r for r,y in base],
         fit=fit,history=history,panels=pan,controls=controls,selected=ids,physical=total,steps=n,wall=time.time()-t,ppo=False,short=short,long=long,
         hashes={p.name:sha(p) for p in dest.glob('*.npz')}))
if __name__=='__main__':
    from joint_continue import main
    main()
