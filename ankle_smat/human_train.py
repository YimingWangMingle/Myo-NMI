"""PPO on the unmodified v1.1 host. All samples come from the current behavior policy."""
from evaluate import *
from collections import deque
import random,copy
import multiprocessing as mp
from resources import pressure
W=P['ppo']
BATCH=W['rollout'];LANES=BATCH//W['horizon']
assert LANES==8 and BATCH==4096 and W['horizon']==512
ENV=None
THREAD_KEYS=('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS')
TERMS=['survival','speed','lateral','lateral_velocity','heading','tracking','stance','activation','smooth','fall','rom']
MODS=dict(startup=('onset_weight',4.),drift=('lateral_velocity',60.),gait=('tracking',2.),saturation=('rom',8.),optimization=('lr_h',2.5e-6))
def config(mode,seed,repairs=()):
    c=dict(mode=mode,seed=seed,input_speed=.90,lr_h=W['lr_h'],lr_value=W['lr_value'],onset_weight=1.,
           **W['base_reward_weights'],rom=2.,horizons=[5,30,90],reference=sha(ROOT/'reference/dev_reference.npz'),
           protocol=sha(HERE/'protocol.yaml'),steps=W['aligned_steps'],repair=list(repairs))
    for name in repairs:
        key,val=MODS[name];c[key]=val
    return c
def signature():
    return {k:sha(HERE/k) for k in ('common.py','trials.py','evaluate.py','human_train.py','protocol.yaml','gait.py','cohort.py','resources.py')}
def torchlib():
    import torch as T
    T.set_num_threads(1)
    if T.get_num_interop_threads()!=1:T.set_num_interop_threads(1)
    assert T.__version__==P['environment']['torch']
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
        self.h,self.an=host()
        self.b=bank('train');self.e=environment(mode,self.b);self.mode=mode
        self.keys=mj.mjtState.mjSTATE_INTEGRATION
        self.reference=target();self.curve=self.reference['curves'];self.period=HZ*120/self.reference['scalars'][:,0]
        self.contact=np.zeros(2,bool)
        self.e.reset(0)
    def reset(self,c,horizon):
        i=int(self.rng.integers(len(self.b['state'])))
        e=self.e;e.reset(i)
        self.i=i;self.limit=int(horizon)*HZ
        self.travel=deque([float(e.x0)],maxlen=51)
        self.act0=e.d.ctrl.copy()
        self.contact=(e.d.sensordata[e.si].reshape(2,2).sum(0)>=20.)
        self.counter=np.zeros(2,int)
        # The reset phase is a training label only. The policy receives no phase channel.
        self.anchor=-np.mod(float(self.b['fraction'][i])+np.array([0.,.5]),1)*self.period
        self.start_x=e.x0
    def observe(self):
        ob=self.e.observe();ob[64]=self.c['input_speed'];return ob
    def snapshot(self):
        e=self.e;s=np.empty(mj.mj_stateSize(e.m,self.keys));mj.mj_getState(e.m,e.d,s,self.keys)
        at={k:copy.deepcopy(getattr(e,k)) for k in ['tick','fell','prev_y','vy','y0','x0','integral','previous_request','previous_force']}
        st={k:copy.deepcopy(getattr(self,k)) for k in ['i','limit','travel','act0','contact','counter','anchor','start_x']}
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
        return terms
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
            e.step(a[t],zero)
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
            if init==A0/'checkpoints/human.pt':
                _,w=host()[0].inputs()
                for a,b in zip(w,pack(self.pi)):np.testing.assert_array_equal(a,b)
            else:
                self.popt.load_state_dict(ck['pi_opt']);self.vopt.load_state_dict(ck['vf_opt'])
                for group in self.popt.param_groups:group['lr']=c['lr_h']
        self.pool=ProcessPoolExecutor(workers,mp_context=mp.get_context('fork'))
    def save(self,name):
        T=self.T
        data=dict(step=self.base+self.steps,base=self.base,added=self.steps,actor=self.pi.state_dict(),critic=self.v.state_dict(),
          pi_opt=self.popt.state_dict(),vf_opt=self.vopt.state_dict(),std=T.from_numpy(self.std),lanes=self.lanes,
          torch_rng=T.get_rng_state(),rng=self.rng.bit_generator.state,config=self.c,code=signature(),lineage=self.base_sha,
          logs=self.logs,best=self.best,worker_count=self.workers,normalization='identity with weight-scaled contacts and tanh(dy), tanh(4vy)',
          resume='same rollout boundary exact RNG + 8 lanes; new block starts resampled train-only lanes')
        save_ck(T,self.path/(name+'.pt'),data)
        params=pack(self.pi)
        compressed(self.path/(name+'.npz'),**{f'p{i}':a for i,a in enumerate(params)})
        h,_=host();x=np.asarray(h.IDENTITY['human_in'],dtype=np.float32)
        np.testing.assert_allclose(h.actor(actor_weights(self.path/(name+'.npz')),x),self.pi(T.from_numpy(x)).detach().numpy(),atol=2e-6,rtol=0)
    def train_batch(self):
        T=self.T;c=self.c;t0=time.monotonic()
        level=0 if self.steps<8*BATCH else (1 if self.steps<24*BATCH else 2)
        if self.base>8150000:level=2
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
                if kl>W['kl']:stopped=True;continue
                obj=adv[ids]*ratio
                bounded=adv[ids]*ratio.clamp(1.-W['clip'],1.+W['clip'])
                loss=-(mask[ids]*T.minimum(obj,bounded)).mean()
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
        self.logs.append(metrics);return metrics
    def close(self):self.pool.shutdown()

def train(c,init,dest,workers=None,end=None):
    lease(180);field();preflight()
    workers=workers or min(LANES,capacity()['workers'])
    dest.mkdir(parents=True,exist_ok=True)
    watch=Monitor(dest/'cpu.jsonl')
    put(dest/'config.json',c)
    m=PPO(c,init,dest,workers)
    initial=m.steps
    try:
        stop=end or c['steps']
        while m.steps<stop:
            lease(180)
            log=m.train_batch()
            put(dest/'progress.json',dict(**log,at=time.time(),workers=m.workers,stage='A1',mode=c['mode']))
            score=float(np.mean([r['reward'] for r in m.logs[-4:]]))
            if score>m.best:
                m.best=score;m.save('best_train')
            if m.steps%(BATCH*4)==0 or m.steps==stop or m.steps==BATCH:
                m.save('latest')
                put(dest/'history.json',m.logs)
                print('PPO',c['mode'],m.steps,'mean',round(log['reward'],4),'falls',log['falls'],'kl',round(log['kl'],5),flush=True)
            row=watch.record(m.steps-initial,m.workers,'sampling and synchronous update')
            if row and row['free_MiB']<1300 and m.workers>1:
                m.close();m.workers-=1
                m.pool=ProcessPoolExecutor(m.workers,mp_context=mp.get_context('fork'))
        load_ck(m.T,dest/'latest.pt')
    finally:
        m.close()
    watch.record(m.steps-initial,0,'block complete',True)
    return dest/'latest.pt'

def resume_test():
    # Two real rollouts with disjoint pre-test development evaluation and no model selection.
    d=STAGE/'smoke'/H
    if (d/'passed.json').exists():return
    c=config('bare' if H=='A' else 'passive',99017)
    init=A0/'checkpoints/human.pt'
    a=PPO(c,init,d/'a',8)
    try:
        if a.steps==0:
            a.train_batch();a.save('latest')
        assert a.steps==4096
        a.train_batch();ref=pack(a.pi);proof=arr(a.lanes[0]['state'])
    finally:a.close()
    b=PPO(c,init,d/'a',8)
    try:
        b.train_batch();match=all(np.array_equal(x,y) for x,y in zip(ref,pack(b.pi)))
        same=proof==arr(b.lanes[0]['state'])
        if not match or not same:raise AssertionError(('continuation',match,same))
        put(d/'passed.json',dict(mode=c['mode'],resume_exact=True,actor=arr(ref[0]),lane=proof,
                    inherited=b.base,unique_steps=8192,duplicate_test_steps=4096,for_selection=False,code=signature()))
        print('exact continuation',H,flush=True)
    finally:b.close()
if __name__=='__main__':
    with lock(ROOT/'ops/locks/A1'):
        preflight();field();resume_test()
