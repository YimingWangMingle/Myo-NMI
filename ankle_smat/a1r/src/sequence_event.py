"""Use the actual strike and the actual ipsilateral interval for offline targets, with no change to observations or evaluation."""
from host_gate import require_worker
require_worker()
from sequence_probe import *
from tasks import check
def triggered(x,r,d,tempo):
    if not r['ok']:return None
    g,q,on,hits=fields(x,r)
    start,sides=np.nonzero(hits)
    if len(start)!=4 or np.any(np.diff(sides)==0) or sides[0]==d['side'] or start[0]<5 or len(x)-start[-1]<7:return None
    stride=start[2:]-start[:2]
    if np.any(stride<41) or np.any(stride>80):return None
    expected=desired()['curves']
    residual=[];masses=[]
    for j,(a,s) in enumerate(zip(start,sides,strict=True)):
        # Performance is evaluated from unshifted events. Filter only the diagnostic training signal.
        since=float(stride[j%2])
        L=np.arange(101)
        main=expected[s];other=expected[1-s]
        k=np.arange(11)
        if a+len(k)>len(x):return None
        ph=100.*k/since
        front=g[a+k,s]-np.interp(ph,L,main[3]);rear=g[a+k,1-s]-np.interp(ph+50.,L,other[3])
        knee=q[a+k,s,1]-np.interp(ph,L,main[1])
        extra=q[a+k,s,2]-np.interp(ph,L,main[2])
        masses.append([g[a,s],g[a+3,1-s],q[a+7,s,1]])
        v=np.c_[front/.155,rear/.17,knee/6.1,extra/19.]
        residual.append(v.ravel()/np.sqrt(len(k)*4))
        if j<2:
            roll=np.linspace(a,start[j+2],101)
            wave=np.column_stack([np.interp(roll,np.arange(len(x)),z) for z in (*q[:,s].T,g[:,s])])
            residual.append(((wave-main.T)/[35.,7.45,14.,.126]).ravel()/np.sqrt(202))
    phase=(d['tick']-d['contact'])/d['period']
    # A soft tempo cost discourages slowing down or shortening the steps to reduce impact.
    residual.extend([(start-(.5+.5*np.arange(4)-phase)*tempo)/6.,np.array([(r['v']-.90)/.077,r['drift']/.077,x[-8:,17].mean()/.156,
              max(0.,.016-r['gap'])/.011,(x[-6:,14].mean()-.9)/.28,max(0.,.84-x[:,9].min())/.02])])
    block=np.c_[(x[:,14]-.90)/.37,(x[:,9]-.897)/.047,x[:,11]/.21,(x[:,10]-x[0,10])/.15,x[:,15]/.34,x[:,17]/.26]
    residual.append(block.ravel()/np.sqrt(len(x)))
    r.update(check=check_events(x,r),transfer=np.mean(masses,0))
    assert r['check']['valid']
    return np.concatenate(residual)
def evaluate_move(job):
    d,path,u,tempo=job
    r,x=step_trial((d,path,u,0,None))
    y=triggered(x,r,d,tempo)
    if y is not None:
        y=np.r_[y,u.ravel()/(3.4*np.sqrt(len(u)))]
        r.update(cost=float(y@y))
    return r,y
def explore(rng,gen,center,sd,moving,direction):
    K=len(center)
    a=rng.standard_normal((20,K,26))*sd
    a*=np.tile([.12,.13,1.18,.95,.79,.65,.76,.91,1.1,1.18,1.04,1.12,1.17],2)
    # Concentrate most trials around one exchange. The remaining ones affect the entire sequence.
    for k,u in enumerate(a[:16]):
        j=(gen+k//4)%4
        mid=(.125+j*.25)*K+rng.uniform(-4.,.45)
        u*=np.exp(-.5*((np.arange(K)-mid)/(1.35+.63*(k%4)))**2)[:,None]*1.91
        if k%4==3:
            v=np.roll(u,K//2,axis=0);u+=v
        if k%4==0:u*=.53
        if k%4==1:u*=1.75
    if gen==0 or not direction.any():return a,-a,rng.standard_normal((8,K,26))*sd*.7
    proposal=np.stack([direction,.42*direction,1.55*direction,.79*direction+.42*moving])
    if not moving.any():more=a[1:5]*.32
    else:more=np.stack([.51*moving,1.12*moving,.67*moving+.3*a[0],.22*moving+.44*a[3]])
    return a,-a,np.concatenate([proposal,more])
def evolution(root,d,path,n,tempo,rng,pool,epochs):
    center=np.zeros((round(n/4.),26));sd=.075;moving=center.copy();direction=center.copy();start=time.time()
    old,base=evaluate_move((d,path,represent(center,n),tempo));assert base is not None
    best=old;ns=old['nsub'];hist=[]
    for gen in range(epochs):
        check()
        if gen%16==0:sd=max(.062,sd)
        a,b,c=explore(rng,gen,center,sd,moving,direction)
        proposals=np.clip(center+np.concatenate([a,b,c]),-1.35,1.35)
        jobs=[(d,path,represent(u,n),tempo) for u in proposals]
        out=list(pool.map(evaluate_move,jobs));ns+=sum(x[0]['nsub'] for x in out)
        delta=proposals-center
        costs=np.array([s.get('cost',1.e5) for s,_ in out]);p=int(np.argmin(costs))
        _,_,direction,sd,_,pairs=update(center,delta[:40],base,out[:40],sd,moving)
        if costs[p]+1.e-8<base@base:
            moving=.66*moving+.9*delta[p];center=proposals[p];best,base=out[p];chosen=p
        else:moving=.63*moving;chosen=-1
        hist.append(dict(epoch=gen,chosen=chosen,pairs=pairs,score=best,scale=float(sd)))
        compressed(root/f'batch-{gen:03}.npz',parameters=proposals,cost=costs,nsub=[row['nsub'] for row,_ in out],
            fall=[row['fall'] for row,_ in out],gap=[row['gap'] for row,_ in out],t=[row['ticks'] for row,_ in out])
        if gen%16==15:
            print(gen,round(best['cost'],2),np.round(best['check']['mean'],3),round(best['v'],2),flush=True)
    u=represent(center,n)
    return u,dict(history=hist,before=old,after=best,elapsed=time.time()-start,physical=ns)
def validate_repeat(root,d,path,u,tempo,score):
    a,x=step_trial((d,path,u,0,root/'pulse.npz'));b=triggered(x,a,d,tempo);assert b is not None
    for k in ['gap','v','drift','nsub']:assert a[k]==score[k]
    pair=[]
    for label,v in [('control',np.zeros_like(u)),('release',u),('repeat',u)]:
        r,y=step_trial((d,path,v,500,root/(label+'.npz')))
        if label!='control':
            np.testing.assert_array_equal(x,y[:len(u)])
            if label=='repeat':assert r['trajectory']==pair[1]['trajectory']
        r.update(check=check_events(y[:len(u)],dict(r,ok=len(y)>=len(u))),post=check_events(y[len(u):],r) if r['ok'] else None)
        pair.append(r)
    r=pair[1]
    usable=bool(r['ok'] and r['post']['valid'] and abs(r['drift'])<.85 and .77<=r['v']<=1.04 and score['check']['valid'])
    return pair,usable,sum(x['nsub'] for x in pair)+a['nsub']
def pilot(tag,i=0,epochs=80):
    assert require_worker() in ('A','B')
    root=Path('logs')/('seqevent-'+tag+'-'+str(i))
    root.mkdir(parents=True,exist_ok=True)
    if (root/'summary.json').exists():return
    p=Path('logs')/('sequence-'+tag+'-'+str(i));v=read(p/'summary.json')
    assert v['source']==sha('src/sequence_probe.py') and v['split']=='train'
    path=Path('servers',tag[6],'output/candidates',tag,'latest.npz')
    d=ready(v['profile']['i'],path);assert all(d[k]==x for k,x in v['profile'].items())
    tempo=min(66.,max(54.,d['period']*1.035));n=round(2.01*tempo)
    print(tag,d['i'],n,flush=True)
    with concurrent.futures.ProcessPoolExecutor(5,mp_context=multiprocessing.get_context('fork'),initializer=init_worker) as pool:
        u,t=evolution(root,d,path,n,tempo,np.random.default_rng(61932),pool,epochs)
        pair,ok,cost=validate_repeat(root,d,path,u,tempo,t['after'])
    put(root/'summary.json',dict(candidate=tag,profile=v['profile'],parent=sha(path),comparison=sha(p/'summary.json'),seed=61932,search=t,
        physical=t['physical']+cost+d['nsub'],source=sha('src/sequence_event.py'),pre=sha('src/sequence_probe.py'),
        split='train',mode='bare',ppo=False,usable=ok,checks=pair))
    print(tag,'repeat',ok,round(pair[1]['v'],3),pair[1]['ticks'],flush=True)
if __name__=='__main__':
    for tag in sys.argv[1:]:pilot(tag)
