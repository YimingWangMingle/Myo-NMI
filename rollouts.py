"""On-policy transitions. Evaluation and training use disjoint reset sources."""
import json
from pathlib import Path
import numpy as np
from walker import Walker, KIT, forward, actor, capacity, TARGET, DT, HZ
from human import DEFAULT

DEV = (0,10,20,30,40,50)


class Rollout:
    def __init__(self, options, rank):
        self.opt = options
        self.cfg=options.path_cfg
        self.max_ticks=int(self.cfg['horizon']*HZ)
        self.rank=rank
        self.rng = np.random.default_rng(options.seed + 1031*rank)
        self.w = w = Walker()
        self.exo = options.mode!='human'
        self.context = options.mode=='context'
        self.c1=self.cfg.get('c1',False)
        if self.c1:assert self.context and options.p0
        if self.exo:
            w.human = actor(options.human)
            self.bank = dict(np.load(options.bank,allow_pickle=False))
            assert set(self.bank['split'])=={'train'}
        w.target = options.input_speed
        cfg = json.loads(DEFAULT.with_name('session_config.json').read_text())['env_params']
        weights = cfg['reward_keys_and_weights']
        ref = w.ref
        self.qw = np.array([weights['qpos_imitation_rewards'][k] for k in w.h.pos])
        self.vw = np.array([weights['qvel_imitation_rewards'][k] for k in w.h.vel])
        self.qref = np.stack([ref['q_'+k] for k in w.h.pos],1)
        self.vref = np.stack([ref['dq_'+k] for k in w.h.vel],1)*(TARGET/ref['dq_pelvis_tx'])[:,None]
        if options.p0 and options.moving_bank and not self.exo:
            with np.load(options.bank,allow_pickle=False) as z:
                assert set(z['split'])=={'train'}
                self.bank={k:z[k] for k in ('state','history','phase')}
                if self.cfg.get('c2human'):
                    self.bank.update(fraction=z['fraction'],source=z['source'])
        if self.cfg['balanced'] and hasattr(self,'bank'):
            with np.load(options.bank) as z:self.bank['phase_bins']=(z['fraction']*8).astype(int)
        self.pool = []
        self.recent = []
        self.reset()

    def reset(self):
        w,rng = self.w,self.rng
        self.rho = (1.,1.)
        self.dynamic = False
        if self.cfg.get('c2human'):
            from c2human import new_episode
            new_episode(self)
        elif self.exo:
            i = rng.integers(len(self.bank['state']))
            if self.cfg['balanced']:
                phase=self.bank['phase_bins']
                i=int(rng.choice(np.flatnonzero(phase==rng.choice(np.unique(phase)))))
            w.reset(state=self.bank['state'][i],history=self.bank['history'][i])
            self.frame = self.bank['phase'][i]
            if self.c1:
                import c1signal
                self.drop=c1signal.draw(rng)
            if self.context and not self.opt.p0:
                kind = rng.integers(4)
                self.dynamic = kind<2
                if kind==2:
                    self.rho = (.98,.95)
                elif kind==3:
                    self.rho = (1.,1.)
        elif self.opt.p0 and self.opt.moving_bank and rng.random()<self.cfg['bank_ratio']:
            i = rng.integers(len(self.bank['state']))
            if self.cfg['balanced']:
                phase=self.bank['phase_bins']
                i=int(rng.choice(np.flatnonzero(phase==rng.choice(np.unique(phase)))))
            w.reset(state=self.bank['state'][i],history=self.bank['history'][i])
            self.frame = self.bank['phase'][i]
        elif self.pool and rng.random()<.30:
            state,self.frame = self.pool[rng.integers(len(self.pool))]
            w.reset(state=state)
        else:
            self.frame = rng.integers(100,3000)
            w.reset(self.frame,1.25,self.opt.align)
        self.recent = []
        self.prev_y = w.d.body('pelvis').xpos[1]
        self.speed_y = 0.
        self.line_y = self.prev_y
        self.travel = [(w.d.body('pelvis').xpos[0],self.prev_y)]
        w.path_width=w.human[0].shape[1] if self.exo else self.cfg['width']

    def device_input(self):
        if self.c1:
            import c1signal
            self.rho=c1signal.profile(self.w.k/HZ,self.cfg['horizon'],self.drop)
            return c1signal.observe(self.w,'revised',self.rho)
        return self.w.device(self.rho if self.context else ())

    def collect(self, policy, std, steps, speed_weight):
        w = self.w
        na = len(std)
        from p0r_auto import gate
        gate()
        no = policy[0].shape[1]
        data = np.empty((steps,no+na+6),np.float32)
        noise = self.rng.standard_normal((steps,na)).astype(np.float32)
        episodes = []
        totals = np.zeros(12)
        timeouts = []
        for i in range(steps):
            if self.dynamic:
                self.rho = capacity(w.k/HZ,30)
            obs=self.device_input() if self.exo else w.obs()
            if self.context:
                w.scale.set(self.rho)
            mu = forward(policy,obs)
            action = mu+std*noise[i]
            prev = w.hist.copy()
            if self.exo:
                fell = w.step(exo=action)
            elif self.cfg.get('c2human') and self.cfg['perturb']:
                drop=.015*min(1.,w.k/800)
                self.rho=(1.-drop,1.-.5*drop)
                w.scale.set(self.rho)
                assist=.055*np.tanh(2*w.device()[2:])
                fell=w.step(raw=action,exo=assist)
            else:
                fell = w.step(raw=action)
            self.frame = (self.frame+TARGET/1.28)%w.length
            if self.cfg.get('c2human'):
                self.frame=100+(self.frame-100)%2900
            j = int(self.frame)
            qd = w.d.qpos[w.h.pi]-self.qref[j]
            vd = w.d.qvel[w.h.vi]-self.vref[j]
            imitation = self.qw@np.exp(-8*qd*qd)+self.vw@np.exp(-8*vd*vd)
            speed = np.exp(-5*(w.d.qvel[w.dx]-TARGET)**2)
            gap = max(w.out[1:3])
            limit = max(0.,(gap-40)/10)**2
            effort = w.out[8]
            torque = w.hist@w.hist
            delta = w.hist-prev
            change = delta@delta
            totals[:7] += (imitation,speed,effort,torque,change,limit,gap)
            reward = DT*(1.+speed_weight*speed+imitation-.01*effort
                         -.002*torque-.02*change-.25*min(limit,9.))
            if self.opt.p0:
                if self.c1:
                    # Centering leaves a positive survival reward even at higher burden weights.
                    reward+=DT*(self.opt.load_cost-.01)*9.4
                    reward+=DT*self.cfg['progress_weight']*(w.d.qvel[w.dx]-.9)
                elif self.cfg.get('c2human'):
                    reward+=DT*(.7-.4*min(limit,6.))
                    if fell:reward-=1.5
                else:
                    assert tuple(self.rho)==(1.,1.)
                if self.opt.lateral:
                    y = w.d.body('pelvis').xpos[1]
                    self.speed_y = .96*self.speed_y + .04*(y-self.prev_y)/DT
                    self.prev_y = y
                    reward -= DT*min(2.,self.opt.lateral*self.speed_y**2)
                reward -= DT*(self.opt.load_cost-.01)*effort
                ey=w.path_prev-self.line_y
                cost=self.cfg['position']*min(4.,ey*ey)
                pc=w.d.body('pelvis').xpos
                self.travel.append((pc[0],pc[1]))
                if len(self.travel)>51:self.travel.pop(0)
                direction=(pc[1]-self.travel[0][1])/max(.45,pc[0]-self.travel[0][0])
                bearing=self.cfg['heading']*min(.25,direction**2) if len(self.travel)>=51 else 0.
                reward-=DT*(cost+bearing+(self.cfg['smooth']-.02)*change)
                totals[7:]+=(DT*cost,DT*min(2.,self.opt.lateral*self.speed_y**2),DT*bearing,
                             DT*self.opt.load_cost*effort,DT*self.cfg['smooth']*change)
            if self.cfg.get('h1'):
                reward += self.augmentation(fell, gap)
            if fell:
                reward -= .5
            end = fell or w.k>=self.max_ticks
            if self.cfg['enabled'] and end and not fell:
                final=self.device_input() if self.exo else w.obs()
                timeouts.append((i,final.copy()))
            data[i,:no] = obs
            data[i,no:no+na] = action
            data[i,-6:] = (noise[i]@noise[i],reward,float(end),float(fell),w.k,w.out[8])
            if not self.exo and not self.cfg.get("c2human"):
                # Samples are only admitted after at least one further second of gait.
                if w.k%10==0 and w.k>=45 and gap<45 and w.d.qvel[w.dx]>.45:
                    self.recent.append((w.k,w.save(),self.frame))
                if self.recent and w.k-self.recent[0][0]>=50 and not fell:
                    _,state,phase = self.recent.pop(0)
                    self.pool.append((state,phase))
                    self.pool = self.pool[-20:]
            if end:
                if self.cfg.get('h1'): self.finish_episode(fell)
                if self.cfg.get('c2human'):
                    self.phase_tried[self.bin]+=1
                    self.phase_bad[self.bin]+=int(fell)
                    episodes.append((w.elapsed,w.distance()/w.elapsed,int(fell),self.bin,self.max_ticks,
                                     self.start_id,w.path_prev-self.line_y,float(w.out[0])))
                else:
                    episodes.append((w.elapsed,w.distance()/w.elapsed,int(fell)))
                self.reset()
        if self.dynamic:
            self.rho = capacity(w.k/HZ,30)
        nxt = self.device_input() if self.exo else w.obs()
        return data,nxt,episodes,totals,len(self.pool),timeouts

    def validate(self, policy, idx, seconds, step=0):
        if self.opt.p0:
            import p0
            p0.dressed = self.w
            opt = self.opt
            mode = 'revised' if self.c1 else (opt.mode if self.exo else 'passive')
            ck = opt.out/f'{step:08d}.npz'
            r = p0.episode(('dev',idx,mode,opt.out/f'dev{step:08d}',opt.human if self.exo else ck,
                            ck if self.exo else None,opt.input_speed,'screen' if self.cfg['enabled'] else False))
            return [float(r[k]) for k in ('seconds','speed','gap','hinge','motor','alt','fall',
                                          'passed','dy','per_s','old')]
        w = self.w
        if self.exo:
            bank = dict(np.load(self.opt.dev,allow_pickle=False))
            assert set(bank['split'])=={'dev'}
            w.reset(state=bank['state'][idx],history=bank['history'][idx])
        else:
            w.reset(DEV[idx],1.25,self.opt.align)
        peak = hinge = torque = 0.
        strikes = []
        last = w.feet()
        for k in range(50*seconds):
            if self.context:
                rho = capacity(k/50,90 if seconds==90 else 30)
                w.scale.set(rho)
            if self.exo:
                done = w.step(exo=forward(policy,w.device(rho if self.context else ())))
            else:
                done = w.step(raw=forward(policy,w.obs()))
            peak = max(peak,*w.out[1:3])
            hinge = max(hinge,w.out[5])
            torque = max(torque,*abs(w.out[3:5]))
            feet = w.feet()
            for a in (0,1):
                if feet[a] and not last[a]:
                    strikes.append(a)
            last = feet
            if done:
                break
        return [float(v) for v in (w.elapsed,w.distance()/w.elapsed,peak,hinge,torque,
                sum(a!=b for a,b in zip(strikes,strikes[1:])),w.fall)]


def worker(options,rank,pipe):
    import traceback
    try:
        train = Rollout(options,rank)
        dev = Rollout(options,100+rank)
        while True:
            op,args = pipe.recv()
            if op=='quit':
                break
            result = train.collect(*args) if op=='train' else dev.validate(*args)
            pipe.send(result)
    except Exception:
        pipe.send(traceback.format_exc())
        raise
