"""Study whether a single weight update can soften three successive contacts without a pulse controller."""
from host_gate import require_worker
require_worker()
import impact_speed as raw
from impact_study import *
from gait import lowpass
from provenance import evidence_digest
def templates():
    m=read('logs/native/summary.json')
    assert m['source']==evidence_digest('src/reference_impact.py',m['source'],'impact') and m['n']==7 and m['development']
    assert m['reference']==sha('reference/dev_reference.npz') and m['trace']==sha('logs/native/subjects.npz')
    return np.asarray(m['mean'],float)
def measurement(data,side,target,bw):
    # No alignment is optimized. Measure the pre-contact heel, both knees and both forces from the actual crossing.
    f=data['force'];q=data['qpos'];N=len(q)
    assert len(f)==N*24 and np.isfinite(f).all()
    hits=np.argwhere(events(f[::24])[1])
    hits=hits[hits[:,0]>=6]
    if len(hits)<3:return None
    j=hits[:3,0]
    if not np.array_equal(hits[:3,1],[side,1-side,side]):return None
    if not(11<=j[0]<=24 and j[-1]+16<N and (np.diff(j)>=18).all() and (np.diff(j)<=44).all()):return None
    z=data['com'][:,2];vz=np.gradient(z,DT);heel=data['sites'][:,:,0,2];toe=data['sites'][:,:,1,2]
    knee=-np.degrees(data['coord'][:,2:4])
    curve=lowpass(f[::24],15.)/bw
    a=[];summary=[];goal=desired()['curves']
    for k,(t,s) in enumerate(hits[:3]):
        stop=24*t;start=stop-8*24
        crosses=np.flatnonzero(f[start:stop-24,s]<20.)
        if not len(crosses):return None
        b=int(start+crosses[-1]+1)
        if not ((f[b:b+4,s]>=20.).all() and f[stop,s]>=20. and f[stop-24,s]>=20. and b>72):return None
        front=[s,1-s];idx=slice(b,b+288);m=target[240:528]
        force=f[idx][:,front]/bw;w=knee[idx][:,front];v=vz[idx]
        past=(heel[b-12,s]-heel[b-48,s])/(DT*36.)
        x0=(target[228,3]-target[192,3])/(DT*36.)
        def bins(y):return y.reshape((12,24,-1)).mean(1).ravel()/np.sqrt(12.)
        entry=(force[:48,0].mean()-m[:48,0].mean())/.22
        unload=(force[60:96,1].mean()-m[60:96,1].mean())/.22
        toe_height=max(0.,heel[b,s]-toe[b,s])/.008
        old=target[240:,4:6]
        phase=np.arange(15)*100./(j[-1]-j[0])
        idx1=np.arange(t,t+15)
        df=curve[idx1,s]-np.interp(phase,np.arange(101),goal[s,3])
        impulse=(f[b:b+120].sum()/bw-120.)*9.81*DT
        balance=((z[b+120]-z[b+119])-(z[b]-z[b-1]))/DT
        assert abs(impulse-balance)<.008
        err=np.r_[bins(force-m[:,:2])/.15,bins(v-m[:,2])/.095,bins(w-m[:,4:6])/6.6,
            entry,unload,1.36*(past-x0)/.31,(v[0]-m[0,2])/.11,(v[48]-m[48,2])/.095,
            toe_height,df/.154/np.sqrt(15.),(w[120]-old[120])/7.]
        a.append(err)
        summary.append([t,b,(t*24-b)*DT,past,v[0],v[48],force[:48,0].mean(),force[72,1],w[120,0],w[120,1],
            np.sqrt(np.mean(df**2)),abs(impulse-balance),float(toe_height>0.)])
    return np.stack(a),np.asarray(summary)
def match(job):
    d,w,ref,n=job
    assert d['split']=='train' and d['legal']==arr(bank('train')['state'][d['i']]) and d['admitted']
    e=sim();assert e.bank is bank('train') and e.suit is None
    nc.rewind(e,d['snapshot'])
    assert e.tick==d['tick'] and not e.fell and not e.other_forces.any()
    start=e.d.qpos.copy();y=e.prev_y
    data,gap=raw.trace(e,w,n)
    steps=len(data['force'])
    end=e.d.qpos
    row=dict(i=d['i'],hash=d['legal'],split='train',ticks=e.tick-d['tick'],sub=steps,side=d['side'],valid=False,gap=gap,fall=e.fell)
    if e.fell or gap< -1.e-8 or steps!=n*24:return row,None
    values=measurement(data,d['side'],ref,e.mg)
    if values is None:return row,None
    packet,info=values
    speed=(end[0]-start[0])*HZ/n;drift=e.prev_y-y
    repeat=(info[-1,0]-info[0,0])
    approach=(data['qpos'][-1,0]-data['qpos'][-35,0])*HZ/34
    terminal=[(speed-.89)/.065,drift/.103,(approach-.89)/.112,e.vy/.35,(end[1]-start[1])/.057,
             max(0.,.018-gap)/.011,(repeat-65.)/6.,np.ptp(np.diff(info[:,0]))/6.]
    err=np.r_[np.asarray(terminal)*[2.5,1.8,1.95,.99,.8,1.7,1.24,.61],packet.flatten()/np.sqrt(3.)]
    assert np.isfinite(err).all() and err.shape==(257,)
    return dict(row,valid=True,speed=speed,drift=drift,approach=approach,cadence=6000./repeat,
        contacts=info,loss=np.sqrt(np.mean(err**2))),err
def group_cost(trials):
    vals=[r['loss'] if r['valid'] else 18.+7.*(r['gap']<0.) for r,v in trials]
    return float(.64*np.mean(vals)+.36*max(vals))
def proposed(x,z,tests,best,v,rng,sigma,M,c):
    # Use paired effects across all three impacts. Penalize unexplained change at the midpoint.
    candidates=[k for k in range(len(z)//2) if all(row['valid'] for j in [k,k+len(z)//2] for row,y in tests[j])]
    valid=[i for i,q in enumerate(tests) if all(r['valid'] for r,y in q)]
    if len(candidates)<3 or not all(r['valid'] for r,y in best):
        idx=sorted(valid or list(range(len(z))),key=lambda i:group_cost(tests[i]))[:4]
        return np.mean(z[idx],0)+rng.normal(size=(8,DIM))*sigma*.34+.18*v
    stack=lambda group:np.concatenate([y for r,y in group])
    Y=stack(best)
    plus=np.stack([stack(tests[k]) for k in candidates]);minus=np.stack([stack(tests[k+len(z)//2]) for k in candidates])
    D=(plus-minus)*.5
    W=(plus+minus)*.5-Y
    dz=np.stack([.5*(z[k]-z[k+len(z)//2]) for k in candidates])
    p=[]
    for protect in [1.,3.]:
        a=np.ones_like(Y).reshape(len(best),-1);a[:,:8]*=protect
        if protect>1.:a[:,8+83:]*=1.33
        scale=a.flatten()
        J=D*scale;h=Y*scale
        N=J@J.T
        sides=np.sum((scale*W)**2,1)
        for ridge in [.19,2.25]:
            weights=np.linalg.solve(N+np.diag(.025+ridge*(.071*np.diag(N)+.39*sides)),-J@h)
            move=weights@dz
            move*=min(1.,2.4/(np.linalg.norm(move)+1.e-7))
            p.extend([.82*move,1.84*move+.18*v])
    return x+np.stack(p)
def probe_energy(name,r):
    field=[v['contacts'] for v,q in r if v['valid']]
    if not field:return [name,'failed']
    speed=np.mean([v['speed'] for v,q in r if v['valid']])
    return [name,round(group_cost(r),4),len(field),round(speed,3),np.round(np.mean(field,0)[:,[6,7,8]],2).tolist()]
def capture(pool,w,ids):
    docs=list(pool.map(nc.example,[(i,j%2,w) for j,i in enumerate(ids)]))
    assert [d['i'] for d in docs]==ids
    return docs
def examine(tag):
    assert require_worker() in ('A','B')
    p=Path('work/migration-input',tag,'latest.npz')
    assert read(Path('work/migration-input',tag,'receipt.json'))['files']['latest.npz']==sha(p)
    w=weights(p);n=read('queue/stride.json')['normal']
    with concurrent.futures.ProcessPoolExecutor(2,mp_context=multiprocessing.get_context('fork'),initializer=init_worker) as pool:
        pairs=[d for d in capture(pool,w,n[27:39]) if d['admitted']]
        trials=list(pool.map(match,[(d,w,templates(),112) for d in pairs]))
        print(probe_energy(tag,trials),flush=True)
if __name__=='__main__' and sys.argv[1:]==['check']:
    for key in ['cycle-A-00185','cycle-B-00067']:examine(key)
def vary(rng,epoch,scale,point,v,metric,c):
    d=rng.normal(size=(12,8,13));d[1::2]*=.53
    for i in range(8):
        mask=np.full(8,.24)
        mask[(i+epoch)%8]=1.79;mask[(i+epoch+4)%8]=1.37
        d[i]*=mask[:,None]
    d[:, :, 0]*=1.95
    if epoch%6==0:d[7:,:,0]=directions(epoch)[:,::13]*rng.uniform(.17,.62,(5,1))/scale
    step=d.reshape(12,-1)*scale
    step[-1]+=.34*v
    return cf.restrict(point+np.vstack([step,-step]),metric,c['radius'])
def run_search(tag,seed,pool):
    assert tag in ('cycle-A-00185','cycle-B-00067') and require_worker() in ('A','B')
    path=Path('work/migration-input',tag,'latest.npz')
    assert read(Path('work/migration-input',tag,'receipt.json'))['files']['latest.npz']==sha(path)
    v=read('queue/stride.json');w=weights(path)
    c=settings(path,v,0 if tag[6]=='B' else 1,seed)
    c.update(epochs=72,starts=4,ctrl=112,ref=sha('logs/native/summary.json'),source=sha('src/three_strikes.py'),
        normal=v['normal'],step=.086,radius=.292,split='train',ppo=False,actor=tag)
    dest=Path('logs','shoot-'+tag);dest.mkdir(exist_ok=True)
    if (dest/'summary.json').exists():
        assert read(dest/'summary.json')['settings']==c
        return
    t=time.time();total=0
    a=v['normal'];train=a[:14];bench=a[14:24];impact=a[27:45]
    assert len(set(train+bench+impact))==42
    hist=list(pool.map(serialize_sweep,[(i,365,w,True) for i in train]))
    total+=sum(r['nsub'] for r,y in hist)
    samples=[d for r,d in hist if r['ok']]
    beta,fit,X=fit_basis(w,samples,c)
    M=cf.sensitivity(w,X,lambda z:apply(w,beta,z),DIM)
    f=dest/'basis.npz'
    if not f.exists():compressed(f,basis=beta,metric=M)
    with np.load(f) as z:
        np.testing.assert_array_equal(z['basis'],beta)
        np.testing.assert_array_equal(z['metric'],M)
    ref=templates()
    docs=capture(pool,w,impact)
    total+=sum(d['steps'] for d in docs)
    use=[d for d in docs if d['admitted']]
    def query(key,coef,points):
        nonlocal total
        f=dest/(key+'.npz');g=f.with_suffix('.json')
        p=np.asarray(coef);spec=dict(c=c,ids=[d['i'] for d in points],values=arr(p),basis=arr(beta),state=[arr(d['snapshot'][0]) for d in points])
        if g.exists():
            u=read(g);assert u['spec']==spec and u['sha']==sha(f)
            with np.load(f) as data:
                rows=[(r,z if r['valid'] else None) for r,z in zip(u['rows'],data['error'],strict=True)]
        else:
            jobs=[(d,apply(w,beta,x),ref,c['ctrl']) for x in p for d in points]
            rows=list(pool.map(match,jobs))
            compressed(f,coef=p,error=[np.zeros(257) if z is None else z for r,z in rows])
            put(g,dict(spec=spec,rows=[r for r,z in rows],sha=sha(f)))
        total+=sum(r['sub'] for r,z in rows)
        n=len(points)
        assert all(r['split']=='train' and r['i']==points[j%n]['i'] and r['hash']==points[j%n]['legal'] for j,(r,z) in enumerate(rows))
        return [rows[j:j+n] for j in range(0,len(rows),n)]
    rng=np.random.default_rng(seed)
    zero=np.zeros(DIM)
    start=query('admission',[zero],use)[0]
    picks=[j for s in [0,1] for j in [i for i,(r,_) in enumerate(start) if r['valid'] and r['side']==s][:2]]
    assert len(picks)==4
    learn=[use[j] for j in picks]
    checkrows=[use[j] for j in range(len(use)) if j not in picks]
    now=[start[j] for j in picks]
    x=zero;velocity=zero;scale=c['step']
    print(tag,'train',probe_energy(0,now),flush=True)
    retain=[zero];history=[]
    for j in range(c['epochs']):
        check()
        d=vary(rng,j,scale,x,velocity,M,c)
        tests=query(f'plus-{j:03}',d,learn)
        step=proposed(x,d,tests,now,velocity,rng,scale,M,c)
        y=cf.restrict(np.clip(step,-3.,3.),M,c['radius'])
        more=query(f'derived-{j:03}',y,learn)
        losses=[group_cost(g) for g in tests+more];pick=int(np.argmin(losses))
        if losses[pick]<group_cost(now):
            now=(tests+more)[pick]
            x0=x;x=np.vstack([d,y])[pick]
            velocity=.67*velocity+.85*(x-x0);scale*=.98 if pick>=24 else 1.11
        else:velocity=.64*velocity;scale*=.785;pick=-1
        scale=float(np.clip(scale,.006,.205))
        history.append(dict(index=j,score=group_cost(now),choices=losses,best=pick,scale=scale))
        if j%8==7:
            print(tag,probe_energy(j+1,now),flush=True)
            retain.append(x.copy())
            put(dest/'progress.json',dict(gen=j+1,cost=group_cost(now),total=total,updated=time.time()))
            if j in (23,47):scale=max(scale,c['step']*.75)
    exact=query('repeat',[x],learn)[0]
    for (r,a1),(u,a2) in zip(now,exact,strict=True):
        assert jsonstr(r)==jsonstr(u)
        np.testing.assert_array_equal(a1,a2)
    witness=query('check',retain,checkrows)
    tests=list(pool.map(sample,[(i,686,apply(w,beta,z)) for z in retain for i in bench]))
    assert all(r['split']=='train' and r['i']==bench[i%len(bench)] for i,(r,y) in enumerate(tests))
    total+=sum(r['nsub'] for r,y in tests)
    compressed(dest/'full.npz',parameters=retain,windows=[np.zeros((2,9,18)) if y is None else y for r,y in tests])
    results=[]
    for j,group in enumerate(witness):
        start0=j*len(bench);extra=tests[start0:start0+len(bench)]
        rec=dict(index=j,qual=sum(r['valid'] for r,u in group),contacts=probe_energy(j,group),stats=summarize(extra),grade=score_group(extra,c))
        results.append(rec)
    put(dest/'summary.json',dict(settings=c,source=c['source'],seed=seed,spec=sha(path),split='train',probes=[d['i'] for d in learn],
        hold=[d['i'] for d in checkrows],projections=train,confirm=bench,training=history,ppo=False,history=results,detail=[r for r,y in tests],
        physical=total,fit=fit,repeat=True,wall=time.time()-t,hashes={p.name:sha(p) for p in dest.glob('*.npz')}))
    print(tag,'done',total,[(r['index'],r['stats']['safe'],r['stats']['hard'],round(r['grade'],2)) for r in results],flush=True)
if __name__=='__main__' and not sys.argv[1:]:
    with concurrent.futures.ProcessPoolExecutor(2,mp_context=multiprocessing.get_context('fork'),initializer=init_worker) as workers:
        for k,tag in enumerate(['cycle-B-00067','cycle-A-00185']):run_search(tag,48631+k,workers)
