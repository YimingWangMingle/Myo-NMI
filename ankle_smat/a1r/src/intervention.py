"""Training-only load-acceptance policies. All network rollouts remain on-policy."""
import ppo,block
from block import *
from selector import *
from adapt import NAMES
from gait import lowpass
import collections
_raw=ppo.Lane
_old_teach=block.teach
_signature=ppo.signature
def signature():
    return dict(**_signature(),intervention=sha('src/intervention.py'),block=sha('src/block.py'),landing=sha('src/landing.py'),cycle=sha('src/supervisor.py'))
def clip_cost(v):return np.sqrt(1.+np.square(v))-1
class CycleLane(_raw):
    def collect(self,job):
        self.trace=[]
        data=super().collect(job)
        x,y,act,returns=data[1:5]
        cfg=job[1].get('intervention',{})
        if not cfg.get('cycle',0) or not self.trace:return data
        # Credit complete strides after collection. Actions have already been sampled by the frozen behavior.
        t=np.array(self.trace)
        stop=np.r_[0,np.flatnonzero(returns[:-1,2])+1,len(t)]
        total=0.
        for a,b in zip(stop[:-1],stop[1:]):
            if b-a<30:continue
            f=t[a:b,:2];on,hits=events(f)
            filtered=lowpass(f,15)/self.e.mg
            knee=lowpass(t[a:b,2:4],6)
            for j in range(2):
                ids=np.flatnonzero(hits[:,j])
                for u,v in zip(ids[:-1],ids[1:]):
                    if v-u<18 or v-u>95:continue
                    actual=np.c_[filtered[u:v,j],knee[u:v,j]]
                    ref=self.curve[j][[3,1]]
                    ph=np.arange(v-u)*100/(v-u)
                    expected=np.column_stack([np.interp(ph,np.arange(101),row) for row in ref])
                    d=(actual-expected)/np.array([P['tol'][3],P['tol'][1]])
                    local=(clip_cost(d[:,0])+.65*clip_cost(d[:,1]))
                    # Capture anticipatory braking, onset speed, and toe unloading in the terminal swing.
                    early=float(np.mean(local[:min(8,len(local))]))
                    cadence=abs(6000/(v-u)-self.reference['scalars'][j,0])/P['tol'][4]
                    duty=abs(np.mean(on[u:v,j])-self.reference['scalars'][j,2])/P['tol'][6]
                    cost=np.minimum(local+.15*min(cadence,4.)+.12*min(duty,4.),8.)*cfg['cycle']/HZ
                    returns[a+u:a+v,1]-=cost
                    q=max(0,u-6);r=.35*min(early,5)*cfg['cycle']/HZ
                    returns[a+q:a+u,1]-=r;total+=float(cost.sum()+(u-q)*r)
        data[5][-1]-=total
        return data
    def reward(self,integral):
        z=self.memory;before=z['heel']
        vec=super().reward(integral)
        cfg=self.c.get('intervention',{})
        if not cfg:return vec
        d=self.e.d;f=vertical(self.e.m,d,self.feet);knee=-np.degrees(d.qpos[[11,28]])
        self.trace.append([*f,*knee])
        if cfg.get('pre',0.):
            hv=(z['heel'][:,2]-before[:,2])*50
            impact=(z['heel'][:,2]<.095)&(hv<-.05)&(~z['contact'])
            # Reward loading compliance in natural units. No state or target signal is appended to observations.
            brake=clip_cost(np.maximum(0.,-hv-.32)/.23)+clip_cost(np.maximum(0.,5.-knee)/4.)
            recent=(z['last']>=0)&(self.e.tick-z['last']<=8)
            angle=clip_cost(np.maximum(0.,10.-knee)/6.)
            over=clip_cost(np.maximum(0.,f/self.e.mg-1.1)/.23)
            vec[-1]-=cfg['pre']*float(np.sum(np.minimum(impact*brake+recent*(angle+over),6)))/HZ
        return vec
def landing_data(folder):
    summary=read(folder/'summary.json');assert summary['condition']=='bare' and summary['split']=='train'
    x=[];y=[];sample=[];n0=0
    for name in summary['accepted']:
        p=folder/'accepted'/f'{name}.npz'
        r=read(p.with_suffix('.json'));assert r['valid'] and sha(p)==r['archive'] and r['state']==arr(bank('train')['state'][r['index']])
        with np.load(p) as z:
            x.extend(z['obs'][:26]);y.extend(z['action'][:26]);sample.extend([True]*26)
            x.extend(z['obs'][65::6]);y.extend(z['baseline'][65::6]);sample.extend([False]*len(z['obs'][65::6]))
        n0+=26
    if not n0:return None
    return np.array(x,'f'),np.array(y,'f'),np.array(sample)
def teach(learner,teacher,root):
    c=learner.c
    if teacher.name!='R2_landing':return _old_teach(learner,teacher,root)
    d=landing_data(teacher);assert d is not None
    x,y,mask=d;th=learner.T
    a,b=np.flatnonzero(mask),np.flatnonzero(~mask)
    X=th.from_numpy(x);Y=th.from_numpy(y)
    importance=th.tensor(np.where(mask,.5/np.mean(mask),.5*c['keep']/np.mean(~mask)),dtype=th.float32)
    learner.teacher=X,Y,importance
    if learner.steps:return
    stats=[]
    for g in learner.popt.param_groups:g['lr']=c['bc_lr']
    for i in range(c['bc_steps']):
        ids=learner.rng.choice(a,128);reg=learner.rng.choice(b,128)
        bc=(learner.pi(X[ids])-Y[ids]).square().mean();keep=(learner.pi(X[reg])-Y[reg]).square().mean()
        loss=bc+c['keep']*keep
        learner.popt.zero_grad(set_to_none=True);loss.backward()
        th.nn.utils.clip_grad_norm_(learner.pi.parameters(),.5,error_if_nonfinite=True);learner.popt.step()
        stats.append(dict(update=i+1,BC=float(bc.detach()),retain=float(keep.detach())))
    for g in learner.popt.param_groups:g['lr']=c['lr_h']
    table(root/'bc.csv',stats);put(root/'teacher.json',dict(frames=len(a),retained=len(b),updates=len(stats),last=stats[-1],source=sha(teacher/'summary.json')))
    learner.save('bc')
def independent_train_probe(task):
    # Never emit PPO samples here. Each task diagnoses a unique training reset under a frozen policy.
    mode,start,path,limit,out=task
    from diagnose import sim,clear
    e=sim(mode);e.reset(start);actor=load()[1].actor;w=weights(path);foot=foot_ids(e.m);a=[];m=[]
    if Path(out).exists():return 0
    for t in range(limit):
        ob=obs(e);u=actor(w,ob)
        if not e.suit:e.step(u,np.zeros(2))
        else:
            from types import SimpleNamespace
            integrate(SimpleNamespace(e=e),u,np.zeros(2))
        m.append(clear(e.d.qpos));a.append([*vertical(e.m,e.d,foot),*-np.degrees(e.d.qpos[[11,28]]),e.d.qpos[e.height],e.d.qvel[e.x]])
        if e.fell:break
    put(out,dict(split='train',index=start,parent=sha(path),ticks=e.tick,fall=e.fell,grid_min_margin=min(m),peak_N=np.max(a,0)[:2],min_height=np.min(a,0)[4],signed_knee_min=np.min(a,0)[2:4]))
    return e.tick
class WithCoverage:
    def __init__(self,exo,items,folder):
        self.exo=exo;self.items=collections.deque(items);self.active=[];self.ticks=0;self.burst=0;self.last=0;self.folder=folder;self.limit=max(1,capacity()['workers']-1)
        self.sampler=[]
    def map(self,f,jobs):
        # PPO retains the same eight lanes. Fill a free core near the end of synchronous collection with a bounded independent probe.
        self.sampler=[self.exo.submit(f,a) for a in jobs]
        for p in self.active:self.ticks+=p.result()
        self.active=[]
        for a in self.sampler:yield a.result()
        if self.burst and self.items and pressure()['free_MiB']>2200:
            self.active=[self.exo.submit(independent_train_probe,self.items.popleft()) for _ in range(min(len(self.items),self.limit,self.burst))]
    def shutdown(self):
        for p in self.active:self.ticks+=p.result()
        put(self.folder/'supplementary.json',dict(issued=len(list((self.folder/'probes').glob('*.json'))),actual_ticks=self.ticks,pending=len(self.items),in_ppo=False))
        self.exo.shutdown()
class EnhancedPPO(ppo.PPO):
    def __init__(self,c,init,folder,workers):
        super().__init__(c,init,folder,workers)
        if 'intervention' in c:
            items=[(c['mode'],i,init.with_suffix('.npz'),40,folder/'probes'/f'{i:02}.json') for i in c['legal'] if not (folder/'probes'/f'{i:02}.json').exists()]
            self.pool=WithCoverage(self.pool,items,folder)
            self.recent=[];self.previous=self.steps
    def train_batch(self):
        if not isinstance(self.pool,WithCoverage):return super().train_batch()
        recent=[]
        if (LOG/'cpu.jsonl').exists():
            for line in (LOG/'cpu.jsonl').read_text().splitlines()[-32:]:
                r=json.loads(line)
                if r['seconds']>=59:recent.append(r['project_cpu'])
        p=self.pool
        if len(recent)>1 and max(recent[-2:])<.95:p.burst=min(p.limit,2 if not self.recent else max(1,p.burst))
        if len(self.recent)>=6:
            a=np.mean(self.recent[-6:-3]);b=np.mean(self.recent[-3:])
            if b<a*.92:p.burst=max(0,p.burst-1)
            elif b>=a*.96 and recent and recent[-1]<.95:p.burst=min(p.limit,p.burst+1)
        result=super().train_batch()
        self.recent.append(BATCH/result['seconds'])
        result.update(supplementary_slots=p.burst,diagnostic_steps=p.ticks)
        return result
def install():
    ppo.Lane=CycleLane;ppo.signature=signature;ppo.ENV=None
    block.PPO=EnhancedPPO;block.teach=teach;block.signature=signature
