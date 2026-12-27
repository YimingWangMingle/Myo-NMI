"""H1 continuous PPO. Each update contains 4,096 real controls, independent of pool size."""
from h1roll import *
from train import as_np,export,DEFAULT,ZipFile,BytesIO
from p0r_conf import load_net
import torch as T
from torch import nn
from pathlib import Path
import signal,sys,math,hashlib
T.set_num_threads(1)
T.set_num_interop_threads(1)
def net(width,n):
    layers=[nn.Linear(width,256),nn.Tanh(),nn.Linear(256,128),nn.Tanh(),nn.Linear(128,n)]
    return nn.Sequential(*(layers+([nn.Tanh()] if n==26 else [])))
def savept(path,d):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        T.save(d,f);f.flush();os.fsync(f.fileno())
    tmp.replace(path)
def counter(opt):
    return int(next(iter(opt.state.values()))['step'].item()) if opt.state else 0
def reference_std():
    with ZipFile(DEFAULT) as z,ZipFile(BytesIO(z.read('policy.pth'))) as p:
        return np.exp(np.frombuffer(p.read('archive/data/0'),'<f4')[:26])
def load_local(p):
    # Only load locally produced worker snapshots after checking the trusted sidecar.
    record=get(p.with_suffix('.sha.json'))
    assert record and sha(p)==record['digest']
    return T.load(p,map_location='cpu',weights_only=False)

class PPO:
    def __init__(self,c,n,resume=None):
        self.c=c.copy();self.n=n;self.aux={};self.episodes=[]
        ck=load_local(resume) if resume else T.load(S/'human.pt',map_location='cpu',weights_only=True)
        if resume:
            assert n==ck['workers'] and ck['host']==H and ck['mode']=='human'
            self.c=c=ck['config'].copy()
            assert ck['train']==sha(path('train')) and ck['seed_sha']==sha(S/'human.pt')
        self.width=c['width']
        self.rng=np.random.default_rng(c['seed']);T.manual_seed(c['seed'])
        self.actor=net(self.width,26);self.critic=net(self.width,1)
        self.pi=T.optim.Adam(self.actor.parameters(),lr=c['lr'],eps=1e-5)
        self.vf=T.optim.Adam(self.critic.parameters(),lr=c['vf_lr'],eps=1e-5)
        for k,m in [('actor',self.actor),('critic',self.critic)]:load_net(m,ck[k],self.width)
        self.base=151552;self.added=0;self.updates=0;self.scale=reference_std()
        if resume:
            self.added=ck['added'];self.updates=ck['updates']
            self.pi.load_state_dict(ck['pi_opt']);self.vf.load_state_dict(ck['vf_opt'])
            self.rng.bit_generator.state=ck['rng'];T.set_rng_state(ck['torch_rng'])
            self.aux=ck['aux']
            assert (counter(self.pi),counter(self.vf))==ck['counts']
        else:
            assert ck['step']==self.base and ck['actor']['0.weight'].shape[1]==66
            z=actor(S/'human.npz')
            for old,new in zip(z,as_np(self.actor)):
                if old.shape!=new.shape:
                    assert not new[:,old.shape[1]:].any()
                    new=new[:,:old.shape[1]]
                np.testing.assert_array_equal(old,new)
        assert ck['step']==self.base+self.added and self.added==4096*self.updates
        self.pool=Pool(c,n,ck.get('lanes') if resume else None)
        self.hash=sha(resume or S/'human.pt')
    def close(self):self.pool.close()
    def save(self,target):
        lanes=self.pool.export()
        assert all(np.isfinite(v['live']['sim']['state']).all() for v in lanes)
        ck=dict(mode='human',host=H,step=self.base+self.added,added=self.added,inherited=self.base,updates=self.updates,
            actor=self.actor.state_dict(),critic=self.critic.state_dict(),config=self.c,workers=self.n,lanes=lanes,
            pi_opt=self.pi.state_dict(),vf_opt=self.vf.state_dict(),counts=(counter(self.pi),counter(self.vf)),
            torch_rng=T.get_rng_state(),rng=self.rng.bit_generator.state,std=T.from_numpy(self.scale*self.c['std']),
            train=sha(path('train')),seed_sha=sha(S/'human.pt'),aux=self.aux)
        savept(target,ck)
        dg=sha(target)
        dump(target.with_suffix('.sha.json'),dict(digest=dg,added=self.added,at=iso(),actors=counter(self.pi),critics=counter(self.vf)))
        self.hash=dg
        return dg
    def inference(self,out):
        export(self.actor,out)
        lin=actor(out)
        samples=np.stack([z['live']['sim']['observation'] for z in self.pool.export()])
        for x,y in zip(as_np(self.actor),lin):np.testing.assert_array_equal(x,y)
        np.testing.assert_allclose(self.actor(T.from_numpy(samples)).detach().numpy(),
            forward(lin,samples),rtol=1.e-5,atol=2.e-6)
        return sha(out)
    def update(self):
        gate();tic=time.monotonic()
        c=self.c;obs=self.width
        weights=as_np(self.actor);std=(self.scale*c['std']).astype(np.float32)
        s=T.from_numpy(std)
        ns=[4096//self.n+int(i<4096%self.n) for i in range(self.n)]
        for g in self.pi.param_groups:g['lr']=c['lr']
        history=self.aux.setdefault('train_onsets',[])
        params=dict(c,_train_history=history) if c.get('startup_mix',0.) else c
        data,nxt,eps,tot,sizes,timeouts=zip(*self.pool.map('collect',[(weights,std,k,params) for k in ns]))
        for lane in eps:
            for e in lane:
                if not e[9] and not e[10] and e[12] is not None:
                    history.append((int(e[5]),int(e[2] and e[0]<20.),float(e[12])))
        del history[:-512]
        elapsed=time.monotonic()-tic
        b=T.from_numpy(np.concatenate(data))
        assert b.shape==(4096,obs+26+6) and T.isfinite(b).all()
        x,a=b[:,:obs],b[:,obs:obs+26]
        old=-.5*b[:,-6]
        reward=b[:,-5].clone();ends=b[:,-4]
        with T.no_grad():
            values=self.critic(x).flatten()
            last=self.critic(T.from_numpy(np.asarray(nxt))).flatten()
            pos=0;adv=T.empty_like(values)
            for i,length in enumerate(ns):
                for t,terminal in timeouts[i]:
                    assert ends[pos+t] and not b[pos+t,-3]
                    reward[pos+t]+=.99*self.critic(T.as_tensor(terminal)).item()
                pos+=length
            # Variable lane sizes for six workers. Keep resets and bootstrap isolated by lane.
            V=values.numpy();E=ends.numpy();rr=reward.numpy();A=adv.numpy();off=0
            for j,length in enumerate(ns):
                v=float(last[j]);carry=0.
                for t in range(off+length-1,off-1,-1):
                    mask=1.-float(E[t])
                    carry=float(rr[t])+.99*mask*v-float(V[t])+.99*.95*mask*carry
                    v=float(V[t]);A[t]=carry
                off+=length
            returns=adv+values;adv=(adv-adv.mean())/(adv.std()+1.e-8)
        # The first two seconds can be rare in long training runs. If activated,
        # weight the original on-policy PPO surrogate once. Never reuse old data.
        onset=(b[:,-2]<=100)
        factor=float(c.get('startup_weight',1.))
        assert 1.<=factor<=8.
        emphasis=1.+(factor-1.)*onset.float()
        emphasis/=emphasis.mean()
        stopped=False;pi_count=0;vf_count=0;kl=clip=0.
        for epoch in range(c['epochs']):
            perm=self.rng.permutation(4096)
            for start in range(0,4096,512):
                ix=perm[start:start+512]
                value=self.critic(x[ix]).flatten()
                lv=(returns[ix]-value).square().mean()
                self.vf.zero_grad(set_to_none=True);lv.backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(),.5,error_if_nonfinite=True)
                self.vf.step();vf_count+=1
                if stopped:continue
                mu=self.actor(x[ix])
                diff=-.5*((a[ix]-mu)/s).square().sum(1)-old[ix]
                ratio=diff.exp()
                kl=float((ratio-1-diff).detach().mean())
                clip=float(((ratio-1).abs()>.2).float().mean())
                if not math.isfinite(kl):raise FloatingPointError('nonfinite KL')
                if kl>.015:stopped=True;continue
                loss=-(emphasis[ix]*T.minimum(adv[ix]*ratio,adv[ix]*ratio.clamp(.8,1.2))).mean()
                self.pi.zero_grad(set_to_none=True);loss.backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(),.5,error_if_nonfinite=True)
                self.pi.step();pi_count+=1
        if not all(T.isfinite(p).all() for m in (self.actor,self.critic) for p in m.parameters()):
            raise FloatingPointError('nonfinite network')
        self.added+=4096;self.updates+=1;self.episodes=sum(eps,[])
        return dict(added=self.added,inherited=self.base,update=self.updates,seconds=time.monotonic()-tic,collect_s=elapsed,
            kl=kl,clip_fraction=clip,startup_steps=int(onset.sum()),startup_weight=factor,actor_updates=pi_count,critic_updates=vf_count,actor_total=counter(self.pi),
            critic_total=counter(self.vf),value_loss=float(lv.detach()),reward=float(b[:,-5].mean()),
            action_saturation=float((a.abs()>=1).float().mean()),terms=(np.sum(tot,axis=0)/4096).tolist(),
            onset_pool=len(history),episode_rows=self.episodes,recovery_pool=sum(sizes),late=int((b[:,-2]>1000).sum()),
            after60=int((b[:,-2]>3000).sum()),timeouts=sum(map(len,timeouts)),lr=c['lr'],std=c['std'])
