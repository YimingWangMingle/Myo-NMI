"""Estimate joint directions across the three existing policy layers from training-only trajectories."""
from host_gate import require_worker
require_worker()
from consistent_study import *
from sequence_event import triggered,ready,points,fields
from training_buffer import align
import contact_fit as cf
NCOEF=STEPS*13
def run_network(w,x):
    h1=np.tanh(x@w[0].T+w[1])
    h2=np.tanh(h1@w[2].T+w[3])
    return h1,h2,np.tanh(h2@w[4].T+w[5])
def projection(features,prefix,timing,strength,ridge):
    # Protect the initial recovery distribution, which is disjoint from the fitting targets.
    x=np.column_stack((features,np.ones(len(features))))
    u=np.column_stack((prefix,np.ones(len(prefix))))
    cov=x.T@x/len(x)+strength*(u.T@u/len(u))+np.eye(x.shape[1])*ridge
    phi=np.linalg.solve(cov,x.T@timing/len(x))
    return phi.T,np.sqrt(np.mean((x@phi-timing)**2,0))
def inverse_basis(w,c,seq):
    xs=[];ps=[];early=[]
    for d in seq:
        p=cycles(d);use=np.isfinite(p).all(1)
        if use.sum()<36:continue
        xs.extend(d['obs'][use]);ps.extend(p[use]);early.extend(d['obs'][:46:2])
    x=np.asarray(xs,dtype=float);u=np.asarray(early,dtype=float)
    assert len(x)>100 and np.isfinite(x).all() and x.shape[1]==67
    h,j,a=run_network(w,x);h0,j0,_=run_network(w,u)
    signals=kernel(np.asarray(ps),c['offset']).reshape(len(x),-1)
    # Local mean derivatives of the two tanh layers over each portion of the step.
    D=signals.T/signals.sum(0)[:,None]
    first=D@(1.-h*h);second=D@(1.-j*j);sat=D@np.abs(a)**3
    layer=[(x,u),(h,h0),(j,j0)]
    dirs=[];detail=[]
    for l,(v,prefix) in enumerate(layer):
        phi,rmse=projection(v,prefix,signals,c['protect'],c['ridge'][l])
        response=[]
        for k in range(signals.shape[1]):
            side=k//STEPS
            ids=np.arange(13)+13*side
            amplitude=(1.+1.25*sat[k,ids])*np.array([.22,.24,.86,.94,.77,.86,.84,.81,1.21,1.1,.97,.9,1.18])
            # Damped least-squares preimages of each desired output direction.
            if l==2:G=np.eye(26)
            else:
                J=w[4]*second[k]
                if l==0:J=(J@w[2])*first[k]
                G=np.linalg.solve(J@J.T+c['damping']*np.eye(26),J)
            response.append(G[ids,:]*amplitude[:,None])
        dirs.append((phi,np.stack(response)*c['share'][l]))
        detail.append(dict(rmse=rmse,depth=l+1,max_gain=float(np.max(abs(dirs[-1][1])))))
    return dirs,dict(frames=len(x),retained=len(u),layers=detail),np.vstack([x[::7],u[::3]])
def project(w,basis,z):
    assert z.shape==(NCOEF,) and np.isfinite(z).all()
    design=np.tile(z.reshape(STEPS,13),(2,1));result=[]
    for l,(phi,direction) in enumerate(basis):
        coeff=np.einsum('jmn,jm->nj',direction,design)
        difference=coeff@phi
        result.extend([(w[2*l]+difference[:,:-1]).astype('f'),(w[2*l+1]+difference[:,-1]).astype('f')])
    return tuple(result)
def action_metric(w,basis,x):
    # Evaluate the full-network directional derivatives, not just those of the output layer.
    a,b,y=run_network(w,x);columns=[]
    for z in np.eye(NCOEF):
        d=[u.astype(float)-p for u,p in zip(project(w,basis,z),w,strict=True)]
        f=(x@d[0].T+d[1])*(1.-a*a)
        g=(f@w[2].T+a@d[2].T+d[3])*(1.-b*b)
        o=(g@w[4].T+b@d[4].T+d[5])*(1.-y*y)
        columns.append(o.ravel())
    F=np.stack(columns)
    M=F@F.T/F.shape[1]+np.eye(NCOEF)*1.e-6
    assert np.isfinite(M).all() and np.min(np.linalg.eigvalsh(M))>0.
    return M
def spec(j):
    shares=[[.31,.47,.22],[.1,.74,.16],[.49,.26,.25],[.04,.56,.40],[.27,.57,.16],[.18,.37,.45]]
    return dict(share=shares[j%6],protect=[.16,.48,.07,.38,.64,.25][j%6],offset=[0.,.045,-.05,.022,-.023][j%5],
        ridge=[.013,.0015,.001],damping=[.037,.023,.064,.011][j%4],radius=[.165,.186,.15,.21][j%4],
        scale=[.084,.061,.102,.076][j%4],split='train',mode='bare',trainable='human',weight=[1.32,2.3,1.,1.66][j%4])
def shot(job):
    d,w,importance=job
    assert d['ready'] and d['split']=='train' and d['i'] in read('queue/stride.json')['normal'] and d['state']==arr(bank('train')['state'][d['i']])
    e=sim();assert e.bank is bank('train') and e.suit is None
    from landing import rewind
    rewind(e,d['fragment']);assert e.tick==d['tick'] and not e.other_forces.any()
    feet=foot_ids(e.m);w=align(w);net=load()[1].actor
    tempo=min(66.,max(54.,d['period']*1.027));n=round(2.086*tempo)
    x0=e.d.qpos[e.x];y0=e.prev_y;gap=d['clearance'];x=[]
    for _ in range(n):
        x.append(points(e,feet))
        checked_step(e,net(w,obs(e)))
        gap=min(gap,e.min_gap)
        if e.fell or gap< -1.e-8:break
    row=dict(i=d['i'],steps=len(x),nsub=round(e.d.time/DT)-24*d['tick'],split='train',BW_N=e.mg,ok=not e.fell and gap>=-1.e-8 and len(x)==n,
          gap=gap,fall=e.fell,v=(e.d.qpos[e.x]-x0)*HZ/len(x),drift=e.prev_y-y0)
    data=np.asarray(x);y=triggered(data,row,d,tempo)
    if y is not None:
        # Explicitly protect the entire knee trajectory as vertical force improves.
        f,q,_,hits=fields(data,row)
        extra=[]
        for j in (0,1):
            a,b=np.flatnonzero(hits[:,j])
            s=np.interp(np.linspace(a,b,101),np.arange(len(q)),q[:,j,1])-target()['curves'][j,1]
            extra.extend(s/(P['tol'][1]*np.sqrt(202)))
        y=np.r_[y,np.asarray(extra)*importance]
        row.update(cost=float(y@y))
    row['usable']=y is not None
    return row,y
def scatter(rng,c,gen,top,direction,path,sd,M):
    a=rng.normal(0.,sd,(16,STEPS,13))
    for j in range(10):
        k=(gen+j*3)%STEPS
        a[j,[(k+u)%STEPS for u in range(3,STEPS)]]=0.
        a[j]*=2.1 if j%3 else 3.3
    a[10:13]*=.48
    a=a.reshape(16,-1)
    extra=(rng.normal(0.,sd*.7,(8,NCOEF)) if not direction.any() else
         np.stack((.4*direction,direction,1.6*direction,.78*direction+.4*path,.33*path+.44*a[0],.86*path+.23*a[4],.9*direction+.36*a[5],.6*direction+.24*a[9])))
    probes=np.clip(np.vstack((a,-a,extra))+top,-2.45,2.45)
    return cf.restrict(probes,M,c['radius'])
def group_cost(group):
    return np.mean([x[0].get('cost',200.+.6*(150-x[0]['steps'])) for x in group])
def transfer_step(state,proposals,out,base,c):
    z,moving,direction,sd=state
    ids=[k for k in range(16) if all(y is not None for r,y in out[k]+out[k+16])]
    baseval=group_cost(base);costs=np.array(list(map(group_cost,out)))
    idx=int(np.argmin(costs));good=costs[idx]+1.e-7<baseval
    dz=proposals[idx]-z if good else np.zeros_like(z)
    path=.64*moving+.9*dz
    if len(ids)>=3 and all(y is not None for r,y in base):
        raw=np.stack([np.concatenate([y for r,y in g]) for g in [base]+[out[j] for j in ids]+[out[j+16] for j in ids]])
        a,b=np.split(raw[1:],2);B=.5*(a-b);C=.5*(a+b)-raw[0]
        g=np.diag(.6*np.sum(C*C,1)+.02*np.sum(B*B,1)+.007)
        p=np.linalg.solve(B@B.T+g,B@raw[0])
        d=-p@(.5*(proposals[ids]-proposals[np.array(ids)+16]))
    else:
        d=np.mean(proposals[np.argsort(costs)[:5]],0)-z+.34*path
    rate=float(np.clip(sd*(1.1 if good else .79),.012,.16))
    return (z+dz,path,d,rate),dict(selected=idx if good else -1,previous=baseval,loss=min(baseval,costs[idx]),pairs=len(ids),scale=rate,costs=costs)
def pilot(tag,j):
    assert require_worker() in ('A','B')
    path=Path('servers',tag[6],'output/candidates',tag,'latest.npz');w=weights(path);c=spec(j)
    dst=Path('logs','deep-'+tag+'-'+str(j));dst.mkdir(parents=True,exist_ok=True)
    if (dst/'summary.json').exists():return
    ids=read('queue/stride.json')['normal'];used=ids[:12];rng=np.random.default_rng(726375+j)
    with concurrent.futures.ProcessPoolExecutor(5,mp_context=multiprocessing.get_context('fork'),initializer=init_worker) as pool:
        samples=list(pool.map(serialize_sweep,[(i,378,w,True) for i in used]))
        basis,fit,x=inverse_basis(w,c,[z for r,z in samples if r['ok']])
        M=action_metric(w,basis,x);ns=sum(r['nsub'] for r,z in samples)
        zero=np.zeros(NCOEF)
        for a,b in zip(project(w,basis,zero),w,strict=True):np.testing.assert_array_equal(a,b)
        anchors=[ready(i,path) for i in used[:6]];ns+=sum(d['nsub'] for d in anchors)
        anchors=[d for d in anchors if d['ready']]
        checks=list(pool.map(shot,[(d,w,c['weight']) for d in anchors]))
        ns+=sum(r['nsub'] for r,y in checks)
        sel=[i for i,(r,y) in enumerate(checks) if r['usable']][:2];assert len(sel)==2
        def run(z):
            nonlocal ns
            jobs=[(anchors[k],project(w,basis,a),c['weight']) for a in z for k in sel]
            out=list(pool.map(shot,jobs));ns+=sum(r['nsub'] for r,y in out)
            return [out[i:i+len(sel)] for i in range(0,len(out),len(sel))]
        hist=[];base=[checks[k] for k in sel];m0=group_cost(base)
        state=(zero,zero,zero,c['scale']);keep=[zero]
        print(tag,j,len(anchors),m0,flush=True)
        for gen in range(42):
            check()
            z,m,d,sd=state;probes=scatter(rng,c,gen,z,d,m,sd,M)
            out=run(probes)
            state,report=transfer_step(state,probes,out,base,c)
            if report['selected']>=0:base=out[report['selected']]
            assert group_cost(base)==report['loss']
            hist.append(report)
            compressed(dst/f'batch-{gen:03}.npz',candidates=probes,costs=report['costs'],steps=[[r['nsub'] for r,y in t] for t in out],top=state[0])
            if (gen+1)%7==0:
                print(gen,round(report['loss'],3),report['pairs'],np.round(np.mean([r['check']['mean'] for r,y in base],0)[:2],4),flush=True)
                if np.linalg.norm(state[0]-keep[-1])>.0001:keep.append(state[0])
        group=[]
        for k,a in enumerate(keep):
            model=project(w,basis,a)
            compressed(dst/f'head-{k}.npz',**{f'p{l}':u for l,u in enumerate(model)})
            records=list(pool.map(checked_packet,[(i,650,model) for i in ids[12:22]]))
            ns+=sum(r['nsub'] for r,y in records);valid=[r['err'] for r,y in records if r['ok']]
            stat=dict(index=k,ok=len(valid),records=[r for r,y in records],mean=np.mean(valid,0) if valid else None)
            print(tag,k,len(valid),np.round(np.array(stat['mean'])[[1,3]],4) if valid else 'none',flush=True);group.append(stat)
    put(dst/'summary.json',dict(source=sha('src/deep_basis.py'),split='train',tag=tag,snapshot=sha(path),config=c,fit=fit,train=used,check=ids[12:22],pairs=[anchors[k]['i'] for k in sel],
       steps=hist,results=group,physical=ns,ppo=False))
if __name__=='__main__':
    for i,n in enumerate(sys.argv[1:]):pilot(n,i)
