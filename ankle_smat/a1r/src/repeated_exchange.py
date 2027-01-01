"""Paired training experiment. Share a leg's muscle residual across steps and legs, then withdraw it."""
from host_gate import require_worker
require_worker()
from sequence_probe import ready,step_trial,fields,check_events,policy_seq,points
from force_modes import orthogonal
from stride_search import *
from tasks import check
from training_buffer import align
K=16
GEN=56
STAGES=['cycle-A-00185','cycle-B-00061']
@functools.lru_cache(maxsize=1)
def goal():return target()['curves']
def schedule(d,z):
    # The pitch and leg order are fixed using only earlier events in the training history.
    assert d['split']=='train' and d['ready'] and d['side'] in [0,1]
    assert d['contact']<d['tick'] and 46<=d['period']<=78
    assert z.shape==(K,13) and np.isfinite(z).all() and np.max(abs(z))<=1.4
    p=d['period'];n=round(2.08*p);j=np.arange(n)
    phase=(d['tick']-d['contact']+j)/p
    mask=np.minimum(1.,np.minimum((j+1)/5.,(n-j)/7.))
    def half(shift):
        b=((phase+.5*shift)*K)%K
        left=np.floor(b).astype(int);part=(b-left)[:,None]
        return ((1.-part)*z[left%K]+part*z[(left+1)%K])*mask[:,None]
    return np.column_stack([half(d['side']),half(1-d['side'])]).astype('f')
def evaluate(r,x,d,z):
    if not r['ok']:return None
    g,q,on,hits=fields(x,r)
    ts,sides=np.nonzero(hits)
    if len(ts)!=4 or np.any(np.diff(sides)==0) or sides[0]==d['side'] or ts[0]<7 or ts[-1]+10>=len(x):return None
    if np.any((np.diff(ts)<17)|(np.diff(ts)>46)):return None
    span=ts[2:]-ts[:2]
    if np.any((span<43)|(span>82)):return None
    curves=goal();alignments=[];space=[];blocks=[];clock=[];states=[]
    # The early and opposite contacts are not fitted to a common time shift.
    # Use exact event locations for the full 101-point signal and at every heel exchange.
    for k in range(2):
        a,b=ts[k],ts[k+2];s=sides[k];u=np.arange(len(x))
        wave=np.stack([np.interp(np.linspace(a,b,101),u,v) for v in (*q[:,s].T,g[:,s])])
        er=wave-curves[s]
        alignments.append(np.sqrt(np.mean(er**2,1)))
        blocks.append((er/np.array([28.,6.8,12.,.119])[:,None]).ravel()/np.sqrt(202.))
        states.append((x[a,9:18]-x[b,9:18])/[.029,.067,.096,.095,.17,.186,.27,.22,.105])
    for k,(t,s) in enumerate(zip(ts,sides)):
        # Time around the four confirmed strikes. Reference channels are right and left separately.
        ids=np.arange(-6,10);other=1-s
        xx=100.*ids/span[k%2]
        prev=ts[k-1] if k else ts[1]-span[1]
        other_phase=100.*(t+ids-prev)/span[1-k%2]
        axis=np.arange(101)
        fg=np.stack([np.interp(xx%100.,axis,curves[s,3]),np.interp(other_phase%100.,axis,curves[other,3])],1)
        kg=np.stack([np.interp(xx%100.,axis,curves[s,1]),np.interp(other_phase%100.,axis,curves[other,1])],1)
        y=g[t+ids][:,[s,other]];dq=q[t+ids][:,[s,other],1]-kg
        pair=orthogonal(y-fg)
        blocks.append((pair/[.234,.132]).ravel()/np.sqrt(64.))
        blocks.append(dq.ravel()/(9.*np.sqrt(128.)))
        space.append([g[t,s],g[t,other],g[t+3,other],q[t+5,s,1],q[t,other,1]])
        clock.append([t,int(s)])
    # Keep the terminal walk close to an attracting cycle. Periodicity excludes forward position.
    tempo=120.*HZ/np.mean(span)
    costs=np.r_[(r['v']-.90)/.082, r['drift']/.112,(x[-7:,14].mean()-.9)/.29,x[-7:,17].mean()/.125,
            max(0.,.023-r['gap'])/.014, max(0.,.84-x[:,9].min())/.028, (tempo-90.)/23.,
            (np.diff(ts)-span.mean()*.5)/4., np.ravel(states)/np.sqrt(27.)]
    dist=np.r_[np.concatenate(blocks),costs,z.ravel()/(1.27*np.sqrt(K*13)),
               np.diff(np.vstack([z,z[0]]),axis=0).ravel()/(1.85*np.sqrt(K*13))]
    assert np.isfinite(dist).all()
    r.update(energy=float(dist@dist),sides=alignments,exchange=space,marks=clock,cadence=tempo)
    return dist
def run_one(d,path,z):
    u=schedule(d,z)
    r,x=step_trial((d,path,u,0,None))
    return r,evaluate(r,x,d,z)
def admit():
    require_worker('B');check()
    assert os.sched_getscheduler(0)==os.SCHED_IDLE
    assert not (ROOT/'queue/after-bare.json').exists() and not Path('servers/B/output/approved-bare.json').exists()
def state_sig(d):
    return dict(i=d['i'],reset=d['state'],time=d['tick'],p=d['period'],last=d['contact'],side=d['side'],snapshot=arr(d['fragment'][0]),obs=arr(d['fragment'][2]))
def solve(base,steps,replies):
    n=len(steps)
    valid=[i for i in range(n) if replies[i] is not None and replies[n+i] is not None]
    if len(valid)<3:return np.zeros_like(steps[0])
    Y=np.stack([.5*(replies[i]-replies[n+i]) for i in valid])
    C=np.stack([.5*(replies[i]+replies[n+i])-base for i in valid])
    S=Y@Y.T
    D=.24*C@C.T+np.diag(.69*np.sum(C**2,1)+.004*np.diag(S)+.0002)
    coef=-np.linalg.solve(S+D,Y@base)
    return np.tensordot(coef,steps[valid],axes=1)*min(1.,2.64/(np.linalg.norm(coef)+1.e-8))
def proposal(rng,k,scale):
    g=rng.normal(0.,scale,(12,K,13))
    g*=np.array([.18,.24,1.06,.94,.92,.83,1.,.94,1.26,1.25,1.2,1.06,1.05])
    for j in range(12):
        c=(k+2*j)%K
        x=np.arange(K);a=np.minimum((x-c)%K,(c-x)%K)
        if j<8:g[j]*=(2.06*np.exp(-.5*(a/(1.+.5*(j%3)))**2)+.08)[:,None]
        if j in [8,9]:g[j]=g[j]*.54+.23*(np.roll(g[j],1,0)+np.roll(g[j],-1,0))
        if j in [10,11]:g[j]*=.24
    return g
def trial(path,d,folder,prefix,setting):
    z=np.zeros((K,13));velocity=z.copy();scale=.137
    total=0;attempts=0;cpu=0.;tree=[];first=None
    for k in range(GEN):
        admit()
        a=folder/f'epoch-{k:03d}.npz';key=a.with_suffix('.json')
        if key.exists():
            doc=read(key)
            assert doc['start']==arr(z) and doc['raw']==sha(a) and doc['setting']==setting
            with np.load(a) as q:
                z=q['center'];velocity=q['velocity'];base=q['objective']
            scale=doc['next'];best=doc['best']
            if k==0:first=doc['before']
        else:
            start=time.process_time();before=arr(z)
            if k==0:
                best,base=prefix;first=best
            assert base is not None
            rng=np.random.default_rng(79123010+k)
            if k in (14,28,42):scale=max(scale,.067)
            u=proposal(rng,k,scale)
            probes=np.clip(z+np.concatenate([u,-u]),-1.4,1.4)
            y=[run_one(d,path,w) for w in probes]
            coeff=solve(base,.5*(probes[:12]-probes[12:]),[v for _,v in y])
            tail=np.stack([coeff,.38*coeff,1.68*coeff,coeff+.45*velocity,.71*velocity,2.25*coeff+.18*velocity,
                           .5*coeff+u[11],.75*coeff+.5*u[10]])
            tests=np.clip(z+tail,-1.4,1.4)
            matrix=np.concatenate([probes,tests]);seen={arr(z):(best,base)}
            seen.update({arr(b):p for b,p in zip(probes,y)})
            amount=sum(p['nsub'] for p,e in y);used=len(y)
            for b in tests:
                digest=arr(b)
                if digest not in seen:
                    seen[digest]=run_one(d,path,b)
                    amount+=seen[digest][0]['nsub'];used+=1
                y.append(seen[digest])
            costs=np.array([r.get('energy',1e9) for r,v in y])
            winner=int(costs.argmin())
            if costs[winner]+1e-9<best['energy']:
                move=matrix[winner]-z;velocity=.68*velocity+move
                best,base=y[winner];z=matrix[winner]
                scale=min(.15,scale*1.093)
            else:
                winner=-1;velocity=.58*velocity;scale=max(.008,scale*.765)
            compressed(a,center=z,velocity=velocity,objective=base,proposals=matrix,energies=costs)
            doc=dict(raw=sha(a),setting=setting,start=before,before=first if not k else None,best=best,pick=winner,next=scale,
                     rows=[r for r,_ in y],substeps=amount,actual=used,cpu=time.process_time()-start)
            put(key,doc)
            if k%8==7:print(path.parent.name,k,round(best['energy'],3),np.round(np.max(best['sides'],0),4),round(best['v'],3),flush=True)
        total+=doc['substeps'];attempts+=doc['actual'];cpu+=doc['cpu'];tree.append(sha(key))
        put(folder/'progress.json',dict(completed=k+1,attempts=attempts,substeps=total,best=best['energy'],at=time.time()))
    return z,first,best,dict(batches=tree,substeps=total,actual=attempts,cpu=cpu)
def follow(folder,path,d,z):
    cost=0;rows=[];u=schedule(d,z);n=len(u)
    for name,change in [('base',np.zeros_like(u)),('applied',u),('repeat',u)]:
        f=folder/(name+'.npz')
        if f.with_suffix('.json').exists():
            r=read(f.with_suffix('.json'));assert r['archive']==sha(f) and r['parent']==sha(path)
            with np.load(f) as q:
                x=q['x'];np.testing.assert_array_equal(change,q['delta'])
            assert arr(x)==r['trajectory'] and r['i']==d['i'] and r['at']==d['tick']
        else:
            r,x=step_trial((d,path,change,500,f))
        cost+=r['nsub']
        before=check_events(x[:n],dict(r,ok=len(x)>=n,v=(x[n-1,8]-x[0,8])*HZ/(n-1) if len(x)>=n else None,drift=x[n-1,10]-x[0,10] if len(x)>=n else None))
        # Speed and drift in the following interval use 499 tick intervals. Check all 500 actions under the parent.
        tail=x[n:]
        stable=False;v=drift=None
        if r['ok']:
            assert len(tail)==500
            v=(tail[-1,8]-tail[0,8])*HZ/499.
            drift=tail[-1,10]-tail[0,10]
            hits=events(tail[:,:2])[1]
            marks=np.argwhere(hits)
            stable=bool(.81<=v<=.99 and abs(drift)<=1. and len(marks)>=10 and np.all(np.diff(marks[:,1])!=0)
                        and all(hits[j:j+250].any(0).all() for j in range(251)))
        if before['valid']:
            before['average']=np.mean(before['cycles'],0)[3:5]
            before['bounds']=np.max(before['cycles'],0)[3:5]
        rows.append(dict(name=name,complete=r['ok'],trajectory=r['trajectory'],gap=r['gap'],fall=r['fall'],released=len(tail),speed_after=v,
                         drift_after=drift,clean=stable,measures=before,trace=sha(f)))
    assert rows[1]['trajectory']==rows[2]['trajectory'] and rows[1]['clean']==rows[2]['clean']
    return rows,cost
def prepare(tag):
    assert tag in STAGES
    path=Path('servers',tag[6],'output/candidates',tag,'latest.npz')
    stamp=read(f'logs/{tag[6]}-candidates-{tag}-sync.json')
    assert stamp['verified'] and sha(path)==stamp['files']['latest.npz']
    v=read('logs/force-modes/summary.json')
    assert v['code']==sha('src/force_modes.py') and v['input']==valid() and v['split']=='train'
    assert v['raw']==sha('logs/force-modes/residuals.npz')
    assert all(r['stats']['exchange']>.7 and r['stats']['vertical']['endpoints']>3. for r in v['results'])
    return path
def pilot(tag):
    admit()
    path=prepare(tag);folder=Path('logs','repeat-'+tag);folder.mkdir(parents=True,exist_ok=True)
    release=folder/'summary.json'
    if release.exists():
        r=read(release);assert r['source']==sha(__file__) and r['parent']==sha(path)
        print(tag,'already complete');return
    start=time.time();cpu=time.process_time();spent=0;origins=[]
    # Keep both the preliminary and the transfer cases entirely inside normal[0:45].
    ids=read('queue/stride.json')['normal'][:12]
    d=None;prefix=None
    for i in ids[:6]:
        p=ready(i,path);spent+=p['nsub'];row=dict(i=i,available=p['ready'])
        origins.append(row)
        if not p['ready']:continue
        r,y=run_one(p,path,np.zeros((K,13)));row['initial']=r;spent+=r['nsub']
        if y is not None:d=p;prefix=(r,y);break
    assert d is not None
    plan=dict(inputs=valid(),code=sha(__file__),parent=sha(path),mode='bare',split='train',case=state_sig(d),schedule=K,epochs=GEN,
              seed=79123010,mechanism=sha('logs/force-modes/summary.json'),sequence=sha('src/sequence_probe.py'),gate=sha('protocol.yaml'))
    if not (folder/'settings.json').exists():put(folder/'settings.json',plan)
    assert read(folder/'settings.json')==plan
    print(tag,d['i'],d['period'],round(prefix[0]['energy'],2),flush=True)
    z,first,best,budget=trial(path,d,folder,prefix,sha(folder/'settings.json'))
    spent+=budget['substeps'];checks=[]
    # Cases 6--11 are never in the parameter search. Keep every unavailable case as well.
    for i in [d['i'],*ids[6:12]]:
        admit()
        q=ready(i,path);spent+=q['nsub']
        if i==d['i']:assert state_sig(q)==state_sig(d)
        if not q['ready']:checks.append(dict(i=i,available=False));continue
        sub=folder/f'release-{i:02}';sub.mkdir(exist_ok=True)
        rows,amount=follow(sub,path,q,z);spent+=amount
        checks.append(dict(i=i,available=True,measures=rows,reset=q['state']))
    record=dict(source=sha(__file__),tag=tag,parent=sha(path),physical=spent,split='train',mode='bare',settings=plan,teacher=False,
        ppo=False,origins=origins,before=first,after=best,search=budget,coeff=arr(z),checks=checks,
        start=start,wall=time.time()-start,cpu=time.process_time()-cpu,worker=H)
    put(release,record)
    print(tag,'repeated',spent,'valid after withdrawal',sum(x['available'] and x['measures'][1]['clean'] for x in checks),len(checks),flush=True)
if __name__=='__main__':
    with lock('work/repeat.lock'):
        for tag in STAGES:pilot(tag)
