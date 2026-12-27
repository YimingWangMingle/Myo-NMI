"""Frozen-base and information-matched C2 policy operations. Actions use normalized units."""
import numpy as np
from c1signal import SCALE
from walker import forward
from p0r_auto import get

def require_human(file):
    candidate=get(file)
    if not candidate or not candidate.get('locked') or not candidate.get('perturbation_checked'):
        raise PermissionError('no qualified frozen human')
    s=candidate['passive']
    if s['n']!=24 or s['passed']<22 or s['bad']!=0:raise PermissionError('passive development guard')
    return candidate

def inputs(mode,obs,rho):
    """Never expose physical capacity to the equal-capacity no-signal control."""
    obs=np.asarray(obs,np.float32)
    if mode=='base':return obs,1.
    if mode=='robust':return np.r_[obs,np.zeros(2,dtype=np.float32)],1.
    if mode=='fixed':rho=(1.,1.)
    elif mode=='swapped':rho=rho[::-1]
    else:assert mode=='true'
    rho=np.asarray(rho,dtype=np.float64)
    cue=(rho-1.)/SCALE
    gate=float(np.clip(np.abs(cue).max(),0.,1.))
    return np.r_[obs,cue.astype('f4')],gate

def request(mode,base,policy,obs,rho,sampled=None):
    z,g=inputs(mode,obs,rho)
    mean=forward(policy,z)
    residual=mean if sampled is None else sampled
    if mode=='base':return residual
    anchor=forward(base,np.asarray(obs,np.float32))
    return anchor if g==0 else anchor+g*residual

def logp(mu,raw,std):
    import torch as t
    return t.distributions.Normal(mu,std).log_prob(raw).sum(-1)

def actor_loss(mu,raw,old,std,advantage,gate):
    # Store the *unscaled* residual sample. Shielding and gating occur only at execution.
    keep=gate>0
    if not keep.any():return None
    diff=logp(mu[keep],raw[keep],std)-old[keep]
    ratio=diff.exp()
    a=advantage[keep]
    a=(a-a.mean())/(a.std(unbiased=False)+1.e-8)
    loss=-(ratio*a).minimum(ratio.clamp(.8,1.2)*a).mean()
    return loss,(ratio-1-diff).detach().mean()

def networks(mode):
    from torch import nn
    width=4 if mode=='base' else 6
    def core(dim):
        return [nn.Linear(width,128),nn.Tanh(),nn.Linear(128,64),nn.Tanh(),nn.Linear(64,dim)]
    pi=nn.Sequential(*core(2),nn.Tanh())
    if mode!='base':
        nn.init.zeros_(pi[4].weight);nn.init.zeros_(pi[4].bias)
    return pi,nn.Sequential(*core(1))

def schedule(seed,count):
    # Materialize before dispatch so that random duration is independent of branch failures.
    rng=np.random.default_rng(seed)
    plans=[]
    for j in range(count):
        start,end,hold,recovery=20.,50.,60.,90.
        drop=[(0.,0.),(.02,.05),(.05,.02),(.035,.035)][j%4]
        if (j//4)%2:
            start=rng.uniform(6,22);end=rng.uniform(32,51)
            hold=rng.uniform(54,64);recovery=rng.uniform(74,90)
            drop=tuple(rng.uniform(0.,.05,2))
        plans.append(dict(knots=[0.,start,end,hold,recovery],drop=drop,seed=int(rng.integers(1<<30))))
    return plans
def physical(spec,t):
    mag=np.interp(t,spec['knots'],[0.,0.,1.,1.,.35])
    return tuple(1.-mag*x for x in spec['drop'])
