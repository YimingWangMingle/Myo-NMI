"""Training-only choice of short causal assistance curves. Branches are not 90 s passes."""
from c2common import *
import multiprocessing as mp
from c1score import pairs
from itertools import product
CONDITIONS={'normal':(0.,0.),'standard':(.02,.05),'mirror':(.05,.02),'bilateral':(.035,.035)}
CURVES=('zero','nominal','lead','lag','left','right')
def curve(obs,tag):
    if tag=='zero':return np.zeros(2,np.float32)
    a=obs.copy()
    if tag in ('lead','lag'):
        dt=.065*(1 if tag=='lead' else -1)
        theta=dt*2*np.pi
        # Linear oscillator phase estimate using the live encoder state.
        a[:2]=obs[:2]*np.cos(theta)+obs[2:]*(6/(2*np.pi))*np.sin(theta)
        a[2:]=obs[2:]*np.cos(theta)-obs[:2]*(2*np.pi/6)*np.sin(theta)
    u=forward(nom,a)
    if tag=='left':u*=np.asarray([.65,1.35])
    if tag=='right':u*=np.asarray([1.35,.65])
    return u
def init_probe(h):
    global w,nom,human,rng,target,vel_addr
    w=Walker();nom=actor(S/'nominal.npz');human=actor(h)
    rng=np.random.default_rng(61210)
    target=[int(w.m.actuator_actadr[m]) for side in w.scale.ids for m,b in side]
    assert len(set(target))==4 and min(target)>=0 and max(target)<26
    vel_addr=[w.m.joint('hip_flexion_'+s).dofadr[0] for s in 'rl']
def short_replay():
    states=[]
    for k in range(15):
        done=w.step(exo=curve(w.device(),'nominal'))
        states.append(np.r_[w.save(),w.obs(),w.hist,w.path_prev,w.path_vy,w.out,w.feet(),p0.loads(w),w.d.time])
        if done:break
    return np.stack(states)
def measure(tag,cond,sp,out):
    restore(w,sp,rng)
    start=p0.pose(w);steps=0;alt=0;last=w.feet();last_foot=-1
    hist=[];mat=np.zeros((24,68));gap=hinge=peak=slew=0.;safe=True
    i26=it=0.;flag=False
    for k in range(600):
        z=.5-.5*np.cos(np.pi*min(1.,k/200))
        rho=1-z*np.array(CONDITIONS[cond]);w.scale.set(rho)
        raw=curve(w.device(),tag);prev=w.hist.copy()
        flag=w.step(exo=raw,trace=mat)
        a=mat[:w.n,42:]
        i26+=w.out[8]*w.n/1200;it+=(a[:,target]**2).sum()/1200
        ankle=w.feet()
        for side in (0,1):
            if ankle[side]>last[side]:
                alt+=int(last_foot>=0 and side!=last_foot);last_foot=side
        last=ankle
        p=p0.pose(w);delta=p[:2]-start[:2];loads=p0.loads(w,check=k==0)
        tau=np.asarray(loads)[[3,11]];power=tau*w.d.qvel[vel_addr]
        peak=max(peak,max(abs(w.out[3:5])));gap=max(gap,max(w.out[1:3]));hinge=max(hinge,w.out[5])
        slew=max(slew,max(abs(w.hist-prev))*50)
        safe=safe and max(abs(w.hist-w.out[3:5]))<1e-6 and max(abs(w.hist))<=min(4.,(w.k-1)*4/50)+1e-5
        steps+=w.n
        hist.append([steps/1200,*rho,*delta,*w.out[:3],*raw*4.,*w.hist,*tau,*power,w.out[8],(a[:,target]**2).sum()/w.n,w.reason])
        if flag:break
    ts=np.asarray(hist);dt=steps/1200;dx,dy=delta;speed=dx/dt
    hard=safe and slew<=32.0001 and peak<=4.00001 and hinge==0
    assert hard or hinge>0
    if tag=='zero':assert peak==0
    full=steps==14400 and not flag
    passes=full and hard and gap<=50 and abs(dy)<=1 and .81<=speed<=.99 and alt>=4 and (tag=='zero' or peak>1e-5)
    np.savez_compressed(out,signal=ts)
    return dict(condition=cond,curve=tag,seconds=dt,completed=bool(full),passed=bool(passes),fall=bool(flag),
       hard=bool(hard),speed=speed,dx=dx,dy=dy,alt=alt,gap=gap,hinge=hinge,motor=peak,slew=slew,
       per_m=i26/dx if dx>0 else None,target=it/dx if dx>0 else None,other=(i26-it)/dx if dx>0 else None,
       request_rms=np.mean(ts[:,8:10]**2)**.5,motor_rms=np.mean(ts[:,10:12]**2)**.5,
       transfer_rms=np.mean(ts[:,12:14]**2)**.5,power=ts[:,14:16].sum(axis=1).mean(),
       activation=ts[:,16].mean(),guard_count=int((ts[:,-1]>0).sum()),trace=sha(out))
def task(args):
    name,i,root,hm,conds,curves=args
    budget(40)
    src=root/name/f'{i:03d}';src.mkdir(exist_ok=True,parents=True)
    z=banks[name];info=dict(split=name,index=i,source=int(z['source'][i]),phase=float(z['fraction'][i]),
                           human=sha(hm),start_sha=arrsha(z['state'][i]))
    if (src/'ok').exists():
        assert (src/'ok').read_text()==sha(src/'metrics.json')
        return get(src/'metrics.json')
    init(w,human,z,i)
    for k in range(5):
        if w.step():raise RuntimeError('fall during initial 100 ms, keep source and record')
    sp=snapshot(w,rng);a=short_replay();restore(w,sp,rng);b=short_replay()
    np.testing.assert_array_equal(a,b)
    dump(src/'replay.json',dict(**info,steps=len(a),error=float(abs(a-b).max()),hash=arrsha(a)))
    records=[]
    for c,k in product(conds,curves):
        budget(8)
        f=src/(c+'-'+k+'.json');q=f.with_suffix('.npz')
        if f.exists():assert get(f)['trace']==sha(q)
        else:dump(f,dict(**info,**measure(k,c,sp,q)))
        records.append(get(f))
    dump(src/'metrics.json',records);dump(src/'ok',sha(src/'metrics.json'),True)
    return records
def run(root,hm,review=False):
    global banks
    banks={n:readbank(path(n)) for n in ('train','wide')}
    root.mkdir(exist_ok=True,parents=True)
    lock(root/'protocol.json',dict(human=sha(hm),nominal=sha(S/'nominal.npz'),code=sha(__file__),
        inputs=sha(R/'inputs.json'),conds={k:list(v) for k,v in CONDITIONS.items()},curves=list(CURVES),header='time rhoL rhoR dx dy zmin gapR gapL reqR reqL cmdR cmdL strapR strapL powerR powerL a2 target2 guard'.split()))
    bins=[int(x*6) for x in banks['train']['fraction']]
    idx=[i for i,x in enumerate(bins) if bins[:i].count(x)<2]
    assert len(idx)==12
    init_probe(hm)
    for name,indices in [('train',idx),('wide',range(24))]:
        if name=='wide':
            selection=get(root/'training-choice.json');assert selection['seal']==sha(root/'train.json')
        jobs=[(name,i,root,hm,list(CONDITIONS),list(CURVES)) for i in indices]
        with mp.get_context('fork').Pool(N) as pool:
            data=sum(pool.map(task,jobs,chunksize=1),[])
        dump(root/(name+'.json'),data)
        if name=='train':
            ranking=select(data)
            dump(root/'training-choice.json',dict(**ranking,seal=sha(root/'train.json')))
            print(iso(),name,ranking,flush=True)
        else:
            final=compare(data,selection)
            dump(root/'comparison.json',final)
            print(iso(),name,{c:(v['n'],v['avg']) for c,v in final.items()},flush=True)
def eligible(a,b):
    return a['passed'] and b['passed'] and abs(a['speed']-b['speed'])<=.03
def select(data):
    def pick(conditions):
        def quality(tag):
            q=[v for v in data if v['condition'] in conditions and v['curve']==tag]
            ref=[v for v in data if v['condition'] in conditions and v['curve']=='zero']
            vals=[100*(1-u['per_m']/v['per_m']) for u,v in zip(q,ref) if eligible(u,v)]
            return (sum(t['passed'] for t in q),sum(t['completed'] for t in q),np.mean(vals) if vals else -1e6)
        return max(CURVES,key=quality)
    return dict(common=pick(CONDITIONS),chosen={c:pick([c]) for c in CONDITIONS})
def compare(data,select):
    answer={}
    for c in CONDITIONS:
        def group(k):return sorted([v for v in data if v['condition']==c and v['curve']==k],key=lambda r:r['source'])
        x=group(select['chosen'][c]);y=group(select['common'])
        assert len(x)==len(y)==24 and all(a['start_sha']==b['start_sha'] for a,b in zip(x,y))
        filt=[(u,v) for u,v in zip(x,y) if eligible(u,v)]
        def gain(key):return [100*(1-i[key]/j[key]) for i,j in filt if j[key]>0]
        val=gain('per_m');err=[abs(a['speed']-.9)-abs(b['speed']-.9) for a,b in filt]
        ci=None
        if len(val)>=10:
            ci=np.percentile(np.random.default_rng(5601).choice(val,size=(10000,len(val))).mean(1),[2.5,97.5]).tolist()
        ok=bool(ci and ci[0]>0 and sum(v['passed'] for v in x)>=sum(v['passed'] for v in y)
            and sum(v['fall'] for v in x)<=sum(v['fall'] for v in y) and np.mean(err)<=0)
        answer[c]=dict(n=len(val),avg=float(np.mean(val)) if val else None,ci=ci,positive=ok,
            target=float(np.mean(gain('target'))) if val else None,other=float(np.mean(gain('other'))) if val else None,
            speed_delta=float(np.mean(err)) if err else None)
    return answer
if __name__=='__main__':
    suffix=sys.argv[1] if len(sys.argv)>1 else 'curves'
    run(R/suffix,Path(sys.argv[2]) if len(sys.argv)>2 else S/'human.npz')
