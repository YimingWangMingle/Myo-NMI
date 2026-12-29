"""Test correlated early exploration only. Deterministic evaluation uses the original actor."""
from contact_study import *
import correlation as cor
LAG=6
def coefficient(lag,t,prior_ticks):
    if not lag or not t or not (0<prior_ticks<5*HZ):return np.float32(0.)
    return np.float32(math.exp(-1./lag))
def propose_action(mu,sigma,z,rho,prev):
    if rho:
        amp=np.float32(np.sqrt(1.-float(rho)**2))
        action=mu+rho*prev+amp*sigma*z
        residual=action-mu
        innovation=(residual-rho*prev)/(sigma*amp)
    else:
        action=mu+sigma*z
        residual=action-mu
        innovation=residual/sigma
    return action,-.5*np.sum(innovation**2),residual
def coefficients(T,s,lag):
    # No cross-lane, cross-reset or cross-rollout dependency. Column 4 is the post-step tick.
    t=T.arange(len(s))
    active=((t%W['horizon'])!=0)&(s[:,4]>1)&(s[:,4]<=5*HZ)
    rho=active.float().view(-1,1)*float(coefficient(lag,1,1))
    return rho,(1.-rho.double().square()).sqrt().float()
def conditional(pi,x,a,sigma,rho,amp,ids):
    prev=(ids-1).clip(min=0)
    # Evaluate both means with the same current parameters. The determinant is fixed in the ratio.
    u=a[ids]-pi(x[ids])
    past=a[prev]-pi(x[prev])
    resid=(u-rho[ids]*past)/(sigma*amp[ids])
    return -.5*resid.square().sum(dim=1)
class Correlated(Contact):
    def collect(self,job):
        lane,c,weights,std,prev,horizon=job
        assert c['mode']==self.mode
        self.lane=lane
        nprev=0 if prev is None else prev['local']['batches']
        self.next_batch=nprev+1
        if prev is None:self.resets=0;self.seen=[];self.lengths=[]
        if 'short_practice' in c['repair']:horizon=schedule(nprev)
        self.c=c;self.rng=np.random.default_rng(np.random.SeedSequence([c['seed'],lane]))
        if prev is None:self.reset(c,horizon)
        else:self.restore(copy.deepcopy(prev))
        e=self.e;zero=np.zeros(2);n=W['horizon']
        x=np.empty((n,67),np.float32);y=np.empty_like(x);a=np.empty((n,26),np.float32)
        out=np.empty((n,5),np.float32);sums=np.zeros(len(TERMS));ends=[]
        noise=self.rng.standard_normal((n,26),dtype=np.float32)
        previous=None
        for t in range(n):
            x[t]=self.observe();mu=self.h.actor(weights,x[t])
            rho=coefficient(c['ar_lag'],t,e.tick)
            a[t],old,previous=propose_action(mu,std,noise[t],rho,previous)
            acc=e.integral
            e.step(a[t],zero)
            vec=self.reward(acc);sums+=vec;y[t]=self.observe()
            end=e.fell or e.tick>=self.limit
            out[t]=old,vec.sum(),end,e.fell,e.tick
            if end:
                ends.append((self.i,e.tick,e.fell,e.prev_y-e.y0,e.d.qpos[e.x]-e.x0))
                self.reset(c,horizon)
        return (lane,x,y,a,out,sums,ends,self.snapshot())
class Optimizer(PPO):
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
        rho,correction=coefficients(T,s,c['ar_lag'])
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
                lr=conditional(self.pi,x,a,sigma,rho,correction,ids)-old[ids]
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
def supports(a,b):
    assert a['policy']==b['policy'] and a['train_only'] and b['train_only'] and not (a['ranked'] or b['ranked'])
    expected=cor.trials(a)
    assert expected==[(r['span'],(r['index'],r['scale'],r['replicate'],r['high_risk'])) for r in b['rows']]
    def metrics(rows):
        stats=cor.summarize(rows)
        assert len(stats)==8
        return [r for r in stats if r['scale']==1.]
    base,normal=metrics(a['rows'])
    test,control=metrics([r for r in b['rows'] if r['span']==LAG])
    return dict(baseline=base,trial=test,ordinary_control=normal,ordinary_trial=control,
           eligible=bool(test['starts']>base['starts'] and test['no_fall']>=base['no_fall'] and control['no_fall']>=normal['no_fall']))
def execute_ar():
    verify_start();q=read(QUEUE)
    if H!='A':raise ValueError('A only')
    if q['complete'] or q.get('ar_done'):return
    if not q.get('ar_active'):
        if not (q.get('contact_done') and q['mode']=='bare' and not q['best']['bare']['passed'] and
                q['needs_audit'] and q.get('remaining_hypotheses') is False):raise ValueError('earlier queue open')
        a=HISTORY/'exploration.json';b=HISTORY/'correlation.json'
        assert read(b)['baseline']==sha(a) and read(b)['code']==sha(HERE/'correlation.py')
        stats=supports(read(a),read(b))
        best=q['best']['bare']
        examine(best['id'],'bare')
        put(HISTORY/'ar-evidence.json',dict(probe=stats,code=sha(__file__),audit=review(SH/best['id']),
            parent=best,notes='New recovery at one more unique training start with no aggregate gain. Hypothesis only.'))
        if not stats['eligible']:return
        q.update(ar_active=True,ar_first=q['next_id'],source=best['id'],repairs=best['repairs']+['correlated_onset'],
                 stalls=0,tried=[],failed_changes=0,pending_change=False,needs_audit=False,remaining_hypotheses=True)
        put(QUEUE,q)
    proof=read(HISTORY/'balance-proof.json')
    while q['mode']=='bare' and not q['complete']:
        wait_peers()
        count=q['next_id']-q['ar_first']
        if count>=9 or (count and (q['jobs'][-1].get('rollback') or q['stalls']>=3)):
            best=q['best']['bare']
            examine(best['id'],'bare')
            put(HISTORY/'ar-closure.json',dict(source=best['id'],audit=review(SH/best['id']),blocks=count))
            q.update(ar_active=False,ar_done=True,needs_audit=True,remaining_hypotheses=False,source=best['id'],
                     repairs=best['repairs'],pending_change=False)
            put(QUEUE,q)
            status('root_cause_review',added=q['added'],best=q['best'])
            return
        if not fresh(q,q['source'],q['repairs']) or q['repairs'][-1]!='correlated_onset':raise ValueError('AR job')
        name=f"{q['branch']}-{q['next_id']:03}-bare"
        c=recipe(dict(q,repairs=q['repairs'][:-1]),proof)
        c.update(repair=q['repairs'],ar_lag=LAG,ar_code=sha(__file__),ar_window_s=5,ar_reset='lane, episode and rollout start')
        status('training',task=name,added=q['added'],parent=q['source'],repair=q['repairs'],workers=capacity()['workers'])
        ht.ENV=Correlated('bare')
        ht.PPO=Optimizer
        try:ck=train(c,file_for(q),STAGE/'checkpoints'/H/name)
        finally:ht.PPO=PPO
        summarize_coverage(ck)
        wait_peers()
        status('development',task=name,added=q['added']+W['aligned_steps'])
        g=batch(name,'bare',ck.with_suffix('.npz'),.9)
        q=update(q,name,g,c)
        status('recorded',task=name,added=q['added'],metrics=summary(g))
    q.update(ar_active=False,ar_done=True)
    put(QUEUE,q)
    if not q['complete']:run()
    else:status('A1_branch_finished',added=q['added'],best=q['best'])
if __name__=='__main__':
    if sys.argv[1:]!=['--resume']:raise SystemExit('supply --resume')
    with lock(ROOT/'ops/locks/A1'):execute_ar()
