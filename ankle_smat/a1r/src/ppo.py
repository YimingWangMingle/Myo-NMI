"""Original eight-lane PPO, A1-R inputs, restricted to the human networks."""
from basis import *
from tasks import check, Meter, WORK, OUT, LOG, write_log
from concurrent.futures import ProcessPoolExecutor
from adapt import init_lane,reset_lane,shaping,integrate,NAMES
import random,copy,multiprocessing as mp
from collections import deque
W=LOCKED['ppo']
assert all(W[k]==v for k,v in P['ppo'].items())
BATCH=W['rollout'];LANES=BATCH//W['horizon']
assert LANES==8 and BATCH==4096 and W['horizon']==512
ENV=None
THREAD_KEYS=('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS')
TERMS=['survival','speed','lateral','lateral_velocity','heading','tracking','stance','activation','smooth','fall','rom']
TERMS.append('natural')
def signature():
    return {k:sha(ROOT/'src'/k) for k in ('basis.py','adapt.py','ppo.py','replay.py')}
def torchlib():
    import torch as T
    T.set_num_threads(1)
    if T.get_num_interop_threads()!=1:T.set_num_interop_threads(1)
    assert T.__version__==LOCKED['environment']['torch']
    return T
def network(T,n):
    nn=T.nn
    return nn.Sequential(nn.Linear(67,256),nn.Tanh(),nn.Linear(256,128),nn.Tanh(),nn.Linear(128,n),*([nn.Tanh()] if n==26 else []))
def save_ck(T,path,data):
    with atomic(path) as f:T.save(data,f)
    put(path.with_suffix('.sha.json'),dict(digest=sha(path),steps=data['step']))
def load_ck(T,p):
    if sha(p)!=read(p.with_suffix('.sha.json'))['digest']:raise ValueError('checkpoint integrity')
    return T.load(p,weights_only=False,map_location='cpu')

class Lane:
    def __init__(self,mode):
        self.an,self.h,_=load()
        self.b=bank('train');self.e=make(mode,'train');self.mode=mode
        self.keys=mj.mjtState.mjSTATE_INTEGRATION
        self.reference=target();self.curve=self.reference['curves'];self.period=HZ*120/self.reference['scalars'][:,0]
        self.contact=np.zeros(2,bool)
        self.e.reset(0);init_lane(self)
    def reset(self,c,horizon):
        i=int(self.rng.choice(c['legal']))
        if c['recover'] and c['difficult'] and self.rng.random()<c['mix']:i=int(self.rng.choice(c['difficult']))
        e=self.e;e.reset(i)
        self.i=i;self.limit=int(horizon)*HZ
        self.travel=deque([float(e.x0)],maxlen=51)
        self.act0=e.d.ctrl.copy()
        self.contact=(e.d.sensordata[e.si].reshape(2,2).sum(0)>=20.)
        self.counter=np.zeros(2,int)
        # The reset phase is a training label only. The policy receives no phase channel.
        self.anchor=-np.mod(float(self.b['fraction'][i])+np.array([0.,.5]),1)*self.period
        self.start_x=e.x0;reset_lane(self)
    def observe(self):
        ob=self.e.observe();ob[64]=self.c['input_speed'];return ob
    def snapshot(self):
        e=self.e;s=np.empty(mj.mj_stateSize(e.m,self.keys));mj.mj_getState(e.m,e.d,s,self.keys)
        at={k:copy.deepcopy(getattr(e,k)) for k in ['tick','fell','prev_y','vy','y0','x0','integral','previous_request','previous_force']}
        st={k:copy.deepcopy(getattr(self,k)) for k in ['i','limit','travel','act0','contact','counter','anchor','start_x','memory']}
        return dict(state=s,ob=self.observe(),attrs=at,local=st,rng=self.rng.bit_generator.state,
                    stroke=e.suit.stroke.copy() if e.suit else None)
    def restore(self,x):
        e=self.e;d=e.d;m=e.m
        self.rng.bit_generator.state=x['rng']
        mj.mj_resetData(m,d);mj.mj_setState(m,d,x['state'],self.keys)
        for k,y in x['attrs'].items():setattr(e,k,y)
        for k,y in x['local'].items():setattr(self,k,y)
        if e.suit:
            e.suit.reset();e.suit.stroke=x['stroke'].copy()
        e.other_forces.fill(0.)
        mj.mj_forward(m,d)
        np.testing.assert_allclose(self.observe(),x['ob'],atol=5e-7,rtol=0.)
        # restore solver warmstart as well after recomputing kinematics
        mj.mj_setState(m,d,x['state'],self.keys)
    def reward(self,integral):
        e=self.e;d=e.d;c=self.c
        self.travel.append(float(d.qpos[e.x]))
        speed=(self.travel[-1]-self.travel[0])*HZ/(len(self.travel)-1)
        raw=d.sensordata[e.si].reshape(2,2).sum(0)
        now=raw>=20
        self.counter=np.where(now!=self.contact,self.counter+1,0)
        update=self.counter>=2;self.contact[update]=now[update];self.counter[update]=0
        self.anchor[update&now]=e.tick
        phase=np.mod((e.tick-self.anchor)/self.period,1)
        i,j=np.rint(phase*100).astype(int)
        ref=np.array([self.curve[0,:,i],self.curve[1,:,j]])
        q=d.qpos
        angles=np.degrees(q[[6,11,12,23,28,29]].reshape(2,3))*[1,-1,1]
        dif=(angles-ref[:,:3])/[18.,9.,8.]
        gait=np.exp(-.5*np.mean(dif*dif))
        stance=np.exp(-3.*np.mean((raw/e.mg-ref[:,3])**2))
        dy=e.prev_y-e.y0
        heading=np.arctan2(d.body('pelvis').xmat[3],d.body('pelvis').xmat[0])
        effort=(e.integral-integral)*HZ
        smooth=np.mean((self.act0-d.ctrl)**2);self.act0=d.ctrl.copy()
        excursion=np.max(np.maximum(0.,angles[:,2]-16.))
        terms=np.array([c['survival'],c['speed']*math.exp(-5*(speed-.9)**2),
                 -c['lateral']*min(dy**2,4.),-c['lateral_velocity']*min(e.vy**2,.16),
                 -c['heading']*min(heading**2,.6),c['tracking']*gait,c['stance']*stance,
                 -c['activation']*effort,-c['smooth']*smooth,-HZ*c['fall']*int(e.fell),
                 -c['rom']*min(2.,(excursion/4.)**2)])/HZ
        extra=shaping(self) if c['natural'] else 0.
        return np.append(terms,extra)
    def collect(self,job):
        lane,c,weights,std,prev,horizon=job
        assert c['mode']==self.mode
        self.c=c;self.rng=np.random.default_rng(np.random.SeedSequence([c['seed'],lane]))
        if prev is None:self.reset(c,horizon)
        else:self.restore(prev)
        e=self.e;zero=np.zeros(2);n=W['horizon']
        x=np.empty((n,67),np.float32);y=np.empty_like(x);a=np.empty((n,26),np.float32)
        out=np.empty((n,5),np.float32);sums=np.zeros(len(TERMS));ends=[]
        noise=self.rng.standard_normal((n,26),dtype=np.float32)
        for t in range(n):
            x[t]=self.observe();mu=self.h.actor(weights,x[t])
            a[t]=mu+std*noise[t]
            old=-.5*np.sum(((a[t]-mu)/std)**2)
            acc=e.integral
            integrate(self,a[t],zero)
            vec=self.reward(acc);sums+=vec;y[t]=self.observe()
            end=e.fell or e.tick>=self.limit
            out[t]=old,vec.sum(),end,e.fell,e.tick
            if end:
                ends.append((self.i,e.tick,e.fell,e.prev_y-e.y0,e.d.qpos[e.x]-e.x0))
                self.reset(c,horizon)
        return (lane,x,y,a,out,sums,ends,self.snapshot())
def rollout(job):
    global ENV
    if ENV is None or ENV.mode!=job[1]['mode']:ENV=Lane(job[1]['mode'])
    return ENV.collect(job)
def gae(reward,v,nv,end,fall):
    assert reward.shape==(LANES,W['horizon'])
    advantage=np.empty_like(reward);carry=np.zeros(LANES)
    for t in range(W['horizon']-1,-1,-1):
        delta=reward[:,t]+W['gamma']*nv[:,t]*(1.-fall[:,t])-v[:,t]
        carry=delta+W['gamma']*W['gae']*(1.-end[:,t])*carry
        advantage[:,t]=carry
    return advantage
def pack(actor):
    return tuple(t.detach().cpu().numpy().copy() for t in actor.parameters())

class PPO:
    def __init__(self,c,init,folder,workers):
        T=self.T=torchlib()
        self.path=folder;folder.mkdir(parents=True,exist_ok=True)
        self.c=c;self.workers=workers;self.rng=np.random.default_rng(c['seed']);T.manual_seed(c['seed'])
        self.pi=network(T,26);self.v=network(T,1)
        self.popt=T.optim.Adam(self.pi.parameters(),lr=c['lr_h'],eps=1e-5)
        self.vopt=T.optim.Adam(self.v.parameters(),lr=c['lr_value'],eps=1e-5)
        here=folder/'latest.pt'
        self.initial=init
        self.base_sha=sha(init)
        self.lanes=[None]*LANES;self.steps=0;self.logs=[];self.best=-float('inf')
        ck=load_ck(T,here if here.exists() else init)
        self.pi.load_state_dict(ck['actor']);self.v.load_state_dict(ck['critic'])
        self.std=ck['std'].detach().cpu().numpy().astype(np.float32).reshape(26)
        if not np.all((self.std>0)&np.isfinite(self.std)):raise ValueError('std')
        if here.exists():
            assert ck['config']==c and ck['lineage']==self.base_sha and ck['code']==signature()
            self.base=ck['base'];self.steps=ck['added'];self.logs=ck['logs'];self.best=ck['best']
            self.lanes=ck['lanes'];self.rng.bit_generator.state=ck['rng']
            T.set_rng_state(ck['torch_rng'])
            self.popt.load_state_dict(ck['pi_opt']);self.vopt.load_state_dict(ck['vf_opt'])
            assert self.steps==len(self.logs)*BATCH
        else:
            self.base=ck['step']
            self.popt.load_state_dict(ck['pi_opt']);self.vopt.load_state_dict(ck['vf_opt'])
            for group in self.popt.param_groups:group['lr']=c['lr_h']
            for group in self.vopt.param_groups:group['lr']=c['lr_value']
            for a,b in zip(weights(init.with_suffix('.npz')),pack(self.pi),strict=True):np.testing.assert_array_equal(a,b)
        self.teacher=None
        self.pool=ProcessPoolExecutor(workers,mp_context=mp.get_context('fork'))
    def save(self,name):
        T=self.T
        data=dict(step=self.base+self.steps,base=self.base,added=self.steps,actor=self.pi.state_dict(),critic=self.v.state_dict(),
          pi_opt=self.popt.state_dict(),vf_opt=self.vopt.state_dict(),std=T.from_numpy(self.std),lanes=self.lanes,
          torch_rng=T.get_rng_state(),rng=self.rng.bit_generator.state,config=self.c,code=signature(),lineage=self.base_sha,
          logs=self.logs,best=self.best,worker_count=self.workers,input_lock=sha('inputs.lock.json'),stage=self.c['stage'],fixed=timing_model(make(self.c['mode'],'train')),normalization='identity with weight-scaled contacts and tanh(dy), tanh(4vy)',
          resume='same rollout boundary exact RNG + 8 lanes; new block starts resampled train-only lanes')
        save_ck(T,self.path/(name+'.pt'),data)
        params=pack(self.pi)
        compressed(self.path/(name+'.npz'),**{f'p{i}':a for i,a in enumerate(params)})
        _,h,_=load();x=np.asarray(h.IDENTITY['human_in'],dtype=np.float32)
        np.testing.assert_allclose(h.actor(weights(self.path/(name+'.npz')),x),self.pi(T.from_numpy(x)).detach().numpy(),atol=2e-6,rtol=0)
    def train_batch(self):
        T=self.T;c=self.c;t0=time.monotonic()
        level=0 if self.steps<8*BATCH else (1 if self.steps<24*BATCH else 2)
        if self.base>8150000:level=2
        check()
        horizon=c['horizons'][level];params=pack(self.pi)
        collected=list(self.pool.map(rollout,[(l,c,params,self.std,self.lanes[l],horizon) for l in range(LANES)]))
        assert [r[0] for r in collected]==list(range(LANES))
        self.lanes=[r[-1] for r in collected];sec=time.monotonic()-t0
        x,y,a,s=[T.from_numpy(np.concatenate([r[j] for r in collected])) for j in range(1,5)]
        assert x.shape==(BATCH,67) and T.isfinite(x).all() and T.isfinite(s).all()
        old=s[:,0];sigma=T.from_numpy(self.std)
        with T.no_grad():
            values=self.v(x).flatten();nxt=self.v(y).flatten()
            adv=T.from_numpy(gae(*(b.numpy().reshape(LANES,-1) for b in (s[:,1],values,nxt,s[:,2],s[:,3])))).flatten()
            ret=adv+values
            ev=float(1.-(ret-values).var()/(ret.var()+1e-10))
            adv=(adv-adv.mean())/(adv.std()+1e-8)
            mask=1.+(c['onset_weight']-1.)*(s[:,4]<100).float()
            mask=mask/mask.mean()
        kls=[];clips=[];psteps=0;stopped=False
        for _ in range(W['epochs']):
            perm=self.rng.permutation(BATCH)
            for j in range(0,BATCH,W['batch']):
                ids=perm[j:j+W['batch']]
                lv=(self.v(x[ids]).flatten()-ret[ids]).square().mean()
                self.vopt.zero_grad(set_to_none=True);lv.backward()
                T.nn.utils.clip_grad_norm_(self.v.parameters(),W['grad_norm'],error_if_nonfinite=True)
                self.vopt.step()
                if stopped:continue
                mu=self.pi(x[ids]);lr=-.5*((a[ids]-mu)/sigma).square().sum(dim=1)-old[ids]
                ratio=lr.exp()
                kl=float((ratio-1-lr).detach().mean());kls.append(kl)
                if not np.isfinite(kl):raise ArithmeticError('KL invalid')
                clips.append(float(((ratio.detach()-1).abs()>W['clip']).float().mean()))
                if kl>c['kl_stop']:stopped=True;continue
                obj=adv[ids]*ratio
                bounded=adv[ids]*ratio.clamp(1.-W['clip'],1.+W['clip'])
                loss=-(mask[ids]*T.minimum(obj,bounded)).mean()
                if self.teacher is not None:
                    tx,ta,importance=self.teacher
                    select=self.rng.integers(0,len(tx),size=128)
                    loss=loss+c['aux']*((self.pi(tx[select])-ta[select]).square().mean(1)*importance[select]).mean()
                self.popt.zero_grad(set_to_none=True);loss.backward()
                T.nn.utils.clip_grad_norm_(self.pi.parameters(),W['grad_norm'],error_if_nonfinite=True)
                self.popt.step();psteps+=1
        if not all(T.isfinite(p).all() for m in [self.pi,self.v] for p in m.parameters()):raise ArithmeticError('nonfinite weights')
        self.steps+=BATCH
        ended=sum((r[6] for r in collected),[])
        falls=[e[1]/HZ for e in ended if e[2]]
        metrics=dict(additional=self.steps,inherited=self.base,seconds=time.monotonic()-t0,collect_s=sec,
                reward=float(s[:,1].mean()),kl=np.mean(kls),kl_max=max(kls),clip=np.mean(clips),value_loss=float(lv.detach()),
                explained=ev,actor_steps=psteps,lr=c['lr_h'],horizon=horizon,
                falls=len(falls),falls_windows=np.histogram(falls,bins=[0,5,10,30,60,91])[0].tolist(),
                completed=len(ended)-len(falls),terms=dict(zip(TERMS,(sum(r[5] for r in collected)/BATCH).tolist())))
        metrics['train_ends']=ended
        metrics['reset_indices']=[int(r[-1]['local']['i']) for r in collected]
        self.logs.append(metrics);return metrics
    def close(self):self.pool.shutdown()
