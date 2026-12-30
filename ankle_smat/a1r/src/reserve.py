"""Train a fixed network to anticipate dorsiflexion overshoot using causal training examples.
Only muscle-network output parameters change. All trials use the locked sensor and physics interfaces.
"""
from stride_search import *
from gait import features,error
def derive(path,w,targets,normal,lead):
    # Estimate linear directions in the final hidden activations from legal training examples.
    # Include ordinary strides so the output changes on the unaffected state distribution stay small.
    x=[];y=[];factors=[];paired=[]
    for i in targets+normal:
        p=path/f'{i:02}.npz';r=read(p.with_suffix('.json'))
        assert r['split']=='train' and r['legal'] and r['mode']=='bare' and r['index']==i
        assert r['archive']==sha(p) and r['policy']==sha(T/'latest.npz')
        with np.load(p) as v:
            count=len(v['action'])
            if r['first_violation'] is not None:count=min(count,int(r['first_violation'])//24+1)
            ix=np.arange(count)
            q=v['q'][ix][:,[12,29]];velocity=v['v'][ix][:,[12,29]]
            force=np.clip(v['force'][ix]/500.,0.,1.)
            angle=np.clip((q-.13)/.175,0,1)
            pred=np.clip((q+lead*np.clip(velocity,-3,5)-.16)/.16,0,1)
            rate=np.clip((velocity+.3)/3.4,0,1)
            flags=np.stack([angle**2,pred**2,pred*rate,pred*force,pred*(1-force),angle*rate,np.clip((q-.22)/.12,0,1)],axis=2)
            a=v['obs'][ix];x.append(a);y.append(flags.reshape(len(a),-1));factors.append(np.full(count,3. if i in targets else 1.))
            if r['first_violation'] is not None:
                k=int(np.argmax((q[-1])));j=max(0,len(a)-4)
                paired.append(dict(i=i,control=j,side=k,actions=v['action'][j,13*k+np.array([10,11,12])],angle=q[j,k],velocity=velocity[j,k]))
    X=np.concatenate(x);Y=np.concatenate(y);sample=np.concatenate(factors)
    h=np.tanh(np.tanh(X@w[0].T+w[1])@w[2].T+w[3])
    A=np.c_[h,np.ones(len(h))];B=sample[:,None]*A
    beta=np.linalg.solve(A.T@B+len(X)*.00045*np.eye(129),B.T@Y)
    assert np.isfinite(beta).all()
    pred=A@beta
    return beta.reshape(129,2,-1),dict(lead=lead,rows=len(X),rmse=np.mean((pred-Y)**2,0)**.5,examples=paired,split='train',
                 response=np.mean(pred[Y>.6]),retention=np.sqrt(np.mean(pred[Y<.02]**2)))
def shift(w,coeff,z):
    # A mirrored projection, fitted with a common vector for both legs. The rollout actor stays unchanged.
    assert z.shape==(7,6) and np.isfinite(z).all()
    indices=[10,11,12,4,5,3]
    amp=np.array([1.7,2.3,3.1,1.,1.,.6])
    return project(w,coeff,z*amp,indices)
def penalty(r):
    if not r['ok']:
        return 9.+float(r['clearance']< -1.e-8)*5.+7.*(1.-r['steps']/r['limit'])+min(2.,max(0.,-r['clearance'])*15)
    if r.get('err') is not None:
        z=np.minimum(np.array(r['err'])/P['tol'],10)
        return float(z@np.array([.06,.22,.10,.36,.15,.12,.1])+6*abs(r['speed']-.9)+1.2*abs(r['drift'])+1.8*r['repeated'])
    return float(abs(r['drift'])*1.3+abs(r['speed']-.9)*1.8+r['instability']+25*max(0.,.03-r['clearance']))
def early(job):
    i,w,n=job
    e=sim();restore(e,i);m,d=e.m,e.d;act=load()[1].actor;foot=foot_ids(m)
    assert clear(d.qpos)>=-1.e-8 and e.bank is bank('train')
    margin=clear(d.qpos);flight=0;worst=0;moving=0.;strain=0.
    for t in range(n):
        checked_step(e,act(w,obs(e)));margin=min(margin,e.min_gap)
        if e.fell or margin< -1.e-8:break
        if t%2==1:
            flight=flight+2 if np.max(vertical(m,d,foot))<20 else 0;worst=max(flight,worst)
            moving+=min(2.,(d.qvel[e.x]-.90)**2)+e.vy**2+55*max(0.,.855-d.qpos[e.height])**2
            strain+=max(0.,.065-e.min_gap)**2
    return dict(i=i,steps=e.tick,nsub=round(d.time/DT),limit=n,clearance=margin,fall=e.fell,ok=(e.tick==n and margin>=-1.e-8 and not e.fell),
            speed=(d.qpos[e.x]-e.x0)/d.time,drift=e.prev_y-e.y0,instability=(moving+140*strain)*2/e.tick+.1*max(0,worst-3)**2,split='train')
def summarize(rows):
    avg=float(np.mean([penalty(r) for r in rows]));bad=sum(r['clearance']< -1.e-8 for r in rows)
    ok=sum(r['ok'] for r in rows)
    return dict(n=len(rows),loss=avg,hard=int(bad),ok=int(ok),steps=sum(r['steps'] for r in rows),physical=sum(r['nsub'] for r in rows))
def plan_reserve(p,v,seed,trial):
    rng=np.random.default_rng(seed)
    normal=[int(i) for i in rng.permutation(v['normal'])]
    return dict(seed=seed,normal=normal,hard=v['hard'],trainable='human',split='train',mode='bare',workers=8,lead=[.05,.075,.035,.09][trial%4],
        population=32,epochs=10+2*(trial%3),horizon=[100,125,150][trial%3],scale=[.32,.55,.22,.40][trial%4],source=sha('src/reserve.py'),parent=sha(p),method='anticipatory ankle reserve')
def search(folder,path,spec):
    assert spec['trainable']=='human' and spec['split']=='train' and spec['mode']=='bare' and spec['parent']==sha(path)
    assert spec['source']==sha('src/reserve.py') and H=='A'
    a=read(Q/'first.json');normal,hard=spec['normal'],spec['hard']
    assert hard==a['hard'] and sorted(normal+hard)==sorted(a['legal'])
    start=time.time();cpu=measure()[0]
    dest=folder/'search';dest.mkdir(exist_ok=True,parents=True)
    if (dest/'summary.json').exists():
        r=read(dest/'summary.json');assert r['spec']==spec and r['proposal']==sha(dest/'initial.npz');return
    check()
    w=weights(path);coeff,stats=derive(OUT/'R1_audit',w,hard,normal[:-10],spec['lead'])
    rng=np.random.default_rng(spec['seed']);mu=np.zeros((7,6));sd=np.full_like(mu,spec['scale'])
    compressed(dest/'projection.npz',beta=coeff)
    pop=spec['population'];epochs=[];leaders=[];sub=0;ticks=0;best=1.e10
    with concurrent.futures.ProcessPoolExecutor(8,mp_context=multiprocessing.get_context('fork'),initializer=init_worker) as ex:
        for it in range(spec['epochs']):
            check()
            # All difficult training starts, plus fresh ordinary train controls, in each comparison.
            ids=hard+[int(i) for i in rng.choice(normal[:-10],4,replace=False)]
            eps=rng.standard_normal((pop//2,7,6));z=np.clip(mu+sd*np.r_[eps,-eps],-1.4,1.4)
            z[0]=0;z[1]=mu
            if leaders:z[2]=leaders[-1]
            jobs=[(i,shift(w,coeff,t),spec['horizon']) for t in z for i in ids]
            seq=list(ex.map(early,jobs));n=len(ids)
            groups=[seq[j*n:(j+1)*n] for j in range(pop)]
            values=[]
            for t,r in zip(z,groups,strict=True):
                u=summarize(r[:len(hard)]);b=summarize(r[len(hard):])
                values.append(u['loss']+.46*b['loss']+.23*np.mean(t*t))
            order=np.argsort(values);elite=z[order[:6]]
            leaders.append(elite[0].copy());best=min(best,min(values))
            mu=mu*.23+.77*np.mean(elite,0);sd=np.maximum(.03,sd*.32+.68*np.std(elite,0))
            report=summarize(seq);sub+=report['physical'];ticks+=report['steps']
            epochs.append(dict(before=summarize(groups[0]),after=summarize(groups[order[0]]),pool=report,best=int(order[0])))
            compressed(dest/f'proposals-{it:02}.npz',params=z,loss=values,sigma=sd)
            put(dest/f'training-{it:02}.json',seq)
            put(LOG/'stride.json',dict(name=folder.name,epoch=it+1,epochs=spec['epochs'],ticks=ticks,physical=sub,updated=time.time()))
        check()
        finalists=[np.zeros_like(mu),mu]+[t for t in leaders if t.any()][-5:]
        ids=hard+normal[-10:];candidates=[];n=len(ids)
        rows=list(ex.map(sweep,[(i,500,shift(w,coeff,t),False) for t in finalists for i in ids]))
        for j in range(len(finalists)):
            group=rows[j*n:(j+1)*n]
            x=summarize(group[:len(hard)]);y=summarize(group[len(hard):])
            sub+=x['physical']+y['physical'];ticks+=x['steps']+y['steps']
            candidates.append(dict(hard=x,ordinary=y,all=group,loss=x['loss']+.68*y['loss'],retention=credible(group[len(hard):])))
        base=candidates[0]
        legal=[i for i,r in enumerate(candidates) if r['hard']['hard']<=base['hard']['hard'] and r['hard']['ok']>=base['hard']['ok'] and r['ordinary']['hard']<=base['ordinary']['hard'] and r['retention']>=base['retention']]
        choose=min(legal,key=lambda i:candidates[i]['loss'])
        selected=shift(w,coeff,finalists[choose])
        compressed(dest/'initial.npz',**{f'p{j}':x for j,x in enumerate(selected)})
        compressed(dest/'finalists.npz',residual=finalists)
        proof=list(ex.map(sweep,[(i,500,selected,str(dest/'check'/f'{i:02}.npz')) for i in ids]))
        for a,b in zip(proof,candidates[choose]['all'],strict=True):
            assert all(a[k]==b[k] for k in ['speed','clearance','i','nsub','ok','drift'])
            sub+=a['nsub'];ticks+=a['steps']
    put(dest/'summary.json',dict(spec=spec,parent=sha(path),proposal=sha(dest/'initial.npz'),stats=stats,epochs=epochs,checked=ids,
          validation=candidates,selected=choose,control_steps=ticks,physical_steps=sub,cpu_s=measure()[0]-cpu,wall=time.time()-start,code=sha('src/reserve.py'),ppo=False))
