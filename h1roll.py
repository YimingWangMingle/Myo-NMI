"""Continuous, train-bank-only rollouts. No device control or strength perturbation."""
import os, random, copy, multiprocessing as mp, traceback, time
from types import SimpleNamespace
import numpy as np
from c2common import R,S,N,H,sha,get,dump,path,snapshot,restore
from p0r_conf import DEFAULTS
from rollouts import Rollout
from walker import DT,forward,actor
from p0r_auto import iso

def initial(host=H):
    return dict(DEFAULTS, enabled=True, c2human=True, h1=True, seed=8115, perturb=False, long=.8,
        width=67 if host=='A' else 69, lr=5e-6,std=.15,position=1.2,lateral=25.,heading=1.2,
        horizon=90, speed_reward=2.5,early_weight=0.,recovery=0.,stride_gain=0.,
        gap_gain=0.,survival=0.,track_gain=0.,vf_lr=5e-4,epochs=8,signal=['tanh(dy)','tanh(4*vy)']+
        ([] if host=='A' else ['atan2(dy1,max(dx1,0.45))','valid1']))
def resources():
    from pathlib import Path
    import shutil
    mb=next(int(v.split()[1])//1024 for v in Path('/proc/meminfo').read_text().splitlines() if v.startswith('MemAvailable:'))
    base=Path('/sys/fs/cgroup')
    def value(f):
        if not (base/f).exists():return None
        v=(base/f).read_text().strip()
        return int(v) if v.isdigit() else None
    for cap,now in [('memory.max','memory.current'),('memory/memory.limit_in_bytes','memory/memory.usage_in_bytes')]:
        if value(cap) and value(now):mb=min(mb,(value(cap)-value(now))//1048576)
    cpu=min(N,len(os.sched_getaffinity(0)))
    q=value('cpu/cpu.cfs_quota_us')
    if q and value('cpu/cpu.cfs_period_us'):cpu=min(cpu,max(1,q//value('cpu/cpu.cfs_period_us')))
    return dict(cpu=cpu,free_mb=mb,free_disk_mb=shutil.disk_usage(R).free//1048576)
def gate():
    r=resources()
    if r['free_mb']<750 or r['free_disk_mb']<3072:raise OSError('resource reserve reached '+str(r))
    assert not os.getenv('P0R_ACTIVE') and os.getenv('H1_ACTIVE')=='1'
def options(cfg):
    return SimpleNamespace(mode='human',bank=path('train'),input_speed=1.25,align=False,p0=True,
        seed=cfg['seed'],moving_bank=True,path_cfg=cfg,lateral=cfg['lateral'],load_cost=cfg['load_cost'])

def speed_adjustment(cfg,travel,instant):
    # The main reward already contains the instantaneous velocity score.
    # Keep its total weight fixed when testing a one-second velocity estimate.
    mix=cfg.get('pace_mix',0.)
    if not mix or len(travel)<51:return 0.
    assert 0.<=mix<=1. and len(travel)==51
    mean_v=(travel[-1][0]-travel[0][0])/(50*DT)
    return DT*cfg['speed_reward']*mix*(np.exp(-5*(mean_v-.90)**2)-np.exp(-5*(instant-.90)**2))

def startup_cost(previous,gap,k,coef):
    # One incremental maximum per original episode. The inherited first frame is
    # measured but never assigned to a policy as a new excursion.
    if k<=1 or k>100 or gap<=previous or coef==0:return 0.
    def risk(g):return min(2.,(max(g-35.,0.)/15.)**2)
    return coef*(risk(gap)-risk(previous))

def startup_distribution(bank,phase,support,history):
    # All observations are from *completed training rollouts* in this PPO pool.
    # Smooth per-source evidence with phase and support side. No evaluation rows.
    ids={int(source):i for i,source in enumerate(bank)}
    assert len(ids)==96
    seen=np.zeros(96);risk=np.zeros(96)
    for source,early,peak in history:
        j=ids[int(source)]
        seen[j]+=1
        risk[j]+=max(float(early),min(1.,max(0.,(peak-41.)/9.)))
    group=phase*4+support
    n=np.bincount(group,weights=seen,minlength=24)
    y=np.bincount(group,weights=risk,minlength=24)
    prior=(y+1)/(n+4)
    rate=(risk+2*prior[group])/(seen+2)
    weights=.025+rate**2
    return .2/len(ids)+.8*weights/weights.sum()

class Training(Rollout):
    def __init__(self,cfg,rank):
        self.hazards=[];self.tail=[];self.recovered=False;self.events=[]
        self.foot_tries=np.zeros((6,4));self.foot_fails=np.zeros((6,4))
        self.phase_tried=np.zeros(6);self.phase_bad=np.zeros(6);self.iter_episodes=0
        super().__init__(options(cfg),rank)
    def reset(self):
        w=self.w
        if self.hazards and self.cfg['recovery'] and self.rng.random()<self.cfg['recovery']:
            self.reinstate(self.hazards[self.rng.integers(len(self.hazards))],False)
            self.recovered=True;self.tail=[];self.max_ticks=4500
            return
        if not hasattr(self,'support'):
            assert len(set(self.bank['source']))==96 and np.min(self.bank['source'])>=100 and np.max(self.bank['source'])<3000
            self.ids=(self.bank['fraction']*6).astype(int)
            self.support=[]
            for state,hist in zip(self.bank['state'],self.bank['history']):
                w.reset(state=state,history=hist);right,left=w.feet()
                self.support.append(int(right)*2+int(left))
            self.support=np.asarray(self.support)
        mix=self.cfg.get('startup_mix',0.)
        assert 0.<=mix<=.65
        focus=bool(mix and self.cfg.get('_train_history')) and self.rng.random()<mix
        if self.cfg['early_weight']==0 and not focus:
            super().reset()
            self.foot=2*w.feet()[0]+w.feet()[1]
        else:
            risk=(self.phase_bad+1)/(self.phase_tried+2)
            prob=.3/6+.7*risk/risk.sum()
            weight=(self.foot_fails+1)/(self.foot_tries+2)
            p=prob[self.ids]*(1+self.cfg['early_weight']*weight[self.ids,self.support])
            p=.25/len(p)+.75*p/p.sum()
            if focus:
                p=startup_distribution(self.bank['source'],self.ids,self.support,self.cfg['_train_history'])
            i=int(self.rng.choice(len(p),p=p))
            self.bin=int(self.ids[i]);self.foot=int(self.support[i])
            self.start_id=int(self.bank['source'][i])
            w.reset(state=self.bank['state'][i],history=self.bank['history'][i])
            self.frame=float(self.bank['phase'][i]);self.iter_episodes+=1
            v=self.cfg['long'];self.max_ticks=int(self.rng.choice([8,25,90],p=[.65*(1-v),.35*(1-v),v]))*50
            self.line_y=self.prev_y=w.path_prev;self.speed_y=0.
            self.travel=[tuple(w.d.body('pelvis').xpos[:2])];w.path_width=self.cfg['width']
        w.out[:]=0.;w.fall=False;w.elapsed=0.;w.reason=0;w.n=0
        self.recovered=False;self.tail=[];self.peak=0.;self.start_k=0;self.gap2=0.
        self.last_right=w.feet()[0];self.stride_ref=None;self.stride_vy=0.
        assert self.line_y==w.line_y and w.target==1.25 and not w.hist.any()
    def physical(self):
        fields=('frame','max_ticks','bin','foot','start_id','prev_y','speed_y','line_y','travel',
                'last_right','stride_ref','stride_vy','recovered','peak','start_k','gap2')
        return dict(sim=snapshot(self.w,self.rng),worker={k:copy.deepcopy(getattr(self,k)) for k in fields})
    def reinstate(self,sp,resume):
        rng=copy.deepcopy(self.rng.bit_generator.state)
        restore(self.w,sp['sim'],self.rng)
        self.gap2=None   # A legacy partial episode cannot supply an onset label.
        for k,v in sp['worker'].items():setattr(self,k,copy.deepcopy(v))
        if not resume:
            self.rng.bit_generator.state=rng
            self.start_k=self.w.k
        assert self.w.path_width==self.cfg['width'] and self.start_id in self.bank['source']
        assert self.line_y==self.w.line_y and not self.w.hist.any()
    def export(self):
        return dict(live=self.physical(),hazards=self.hazards,tail=self.tail,
            stats={k:getattr(self,k) for k in ('phase_tried','phase_bad','foot_tries','foot_fails','iter_episodes')})
    def resume(self,sp):
        self.reinstate(sp['live'],True)
        self.hazards=sp['hazards'];self.tail=sp['tail']
        for k,v in sp['stats'].items():setattr(self,k,v)
    def configure(self,c):
        assert c['width']==self.cfg['width'] and not c['perturb']
        self.cfg.update(c);self.opt.lateral=c['lateral']
    def augmentation(self,fell,gap):
        w=self.w
        if w.out[3]!=0 or w.out[4]!=0 or w.hist.any():raise ArithmeticError('motor nonzero')
        onset=startup_cost(self.peak,gap,w.k,self.cfg.get('gap_onset',0.))
        if self.gap2 is not None and w.k<=100:self.gap2=max(self.gap2,float(gap))
        self.peak=max(self.peak,gap);y=w.path_prev
        right=w.feet()[0]
        if right and not self.last_right:
            if self.stride_ref is not None:
                k,py=self.stride_ref
                if 20<=w.k-k<=100:self.stride_vy=(y-py)/((w.k-k)*DT)
            self.stride_ref=(w.k,y)
        self.last_right=right
        if not fell and w.k%25==0 and self.max_ticks>=1250 and not self.recovered:
            self.tail=(self.tail+[self.physical()])[-7:]
        c=self.cfg
        adjust=speed_adjustment(c,self.travel,w.d.qvel[w.dx])
        return adjust-onset+DT*(c['survival']-c['stride_gain']*min(.16,self.stride_vy**2)
            -c['gap_gain']*min(4.,max(0.,(gap-38)/12)**2)
            -c['track_gain']*min(.36,(y-self.line_y+1.0*self.stride_vy)**2))
    def finish_episode(self,fell):
        self.foot_tries[self.bin,self.foot]+=1
        self.foot_fails[self.bin,self.foot]+=int(fell and self.w.k<=1000)
        if fell and self.w.k>=1000 and not self.recovered:
            xs=[x for x in self.tail if 50<=self.w.k-x['sim']['attrs']['k']<=150]
            if xs:self.hazards=(self.hazards+[xs[len(xs)//2]])[-10:]
        self.events.append((int(self.foot),int(self.recovered),int(self.start_k),self.peak,self.gap2))

def worker(pipe,cfg,rank):
    try:
        random.seed(cfg['seed']+rank);np.random.seed(cfg['seed']+rank)
        env=Training(cfg,rank)
        pipe.send('ok')
        while True:
            cmd,body=pipe.recv()
            if cmd=='close':break
            if cmd=='state':res=env.export()
            elif cmd=='resume':
                env.resume(body);res=env.w.obs()
            elif cmd=='collect':
                weights,std,chunk,params=body
                env.configure(params);env.events=[]
                data,nxt,eps,tot,_,timeouts=env.collect(weights,std,chunk,params['speed_reward'])
                assert np.isfinite(data).all() and np.isfinite(nxt).all() and len(eps)==len(env.events)
                res=(data,nxt,[tuple(e)+tuple(a) for e,a in zip(eps,env.events)],tot,len(env.hazards),timeouts)
            else:raise ValueError(cmd)
            pipe.send(res)
    except (EOFError,BrokenPipeError):pass
    except BaseException:pipe.send(dict(error=traceback.format_exc()))
    finally:pipe.close()

class Pool:
    def __init__(self,c,n,state=None):
        self.workers=[];self.conns=[];self.n=n
        try:
            for rank in range(n):
                ctx=mp.get_context('fork');left,right=ctx.Pipe()
                proc=ctx.Process(target=worker,args=(right,c,rank),daemon=True);proc.start();right.close()
                self.conns.append(left);self.workers.append(proc)
            assert self.receive()==['ok']*n
            if state is not None:
                assert len(state)==n
                ans=self.map('resume',state)
                for a,b in zip(ans,state):np.testing.assert_array_equal(a,b['live']['sim']['observation'])
        except BaseException:
            self.close();raise
    def receive(self):
        res=[]
        for p in self.conns:
            if not p.poll(240):raise TimeoutError('training worker failed to respond')
            z=p.recv()
            if isinstance(z,dict) and 'error' in z:raise RuntimeError(z['error'])
            res.append(z)
        return res
    def map(self,k,items):
        assert len(items)==self.n
        for p,it in zip(self.conns,items):p.send((k,it))
        return self.receive()
    def export(self):return self.map('state',[None]*self.n)
    def close(self):
        for p in self.conns:
            try:p.send(('close',None))
            except (BrokenPipeError,EOFError,OSError):pass
        for p in self.workers:
            p.join(2)
            if p.is_alive():p.terminate();p.join()
        for p in self.conns:p.close()
