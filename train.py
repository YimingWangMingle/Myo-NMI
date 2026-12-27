"""Restartable PPO for passive wearer adaptation, nominal and context control."""
import argparse
from io import BytesIO
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import time
from zipfile import ZipFile
import numpy as np
from rollouts import worker
from human import Stage2, DEFAULT


import p0r_conf as cfg
from p0r_auto import gate,dump

def args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['human','nominal','context'])
    p.add_argument('out',type=Path)
    p.add_argument('--human',type=Path)
    p.add_argument('--nominal',type=Path)
    p.add_argument('--bank',type=Path)
    p.add_argument('--dev',type=Path)
    p.add_argument('--input-speed',type=float,default=1.25)
    p.add_argument('--align',action='store_true')
    p.add_argument('--workers',type=int,default=8)
    p.add_argument('--chunk',type=int,default=512)
    p.add_argument('--batch',type=int,default=512)
    p.add_argument('--epochs',type=int,default=10)
    p.add_argument('--steps',type=int,required=True)
    p.add_argument('--save',type=int,default=50000)
    p.add_argument('--validate',type=int,default=5)
    p.add_argument('--seed',type=int,default=5601)
    p.add_argument('--lr',type=float)
    p.add_argument('--std',type=float)
    p.add_argument('--switch',type=int,default=500000)
    p.add_argument('--resume',type=Path)
    p.add_argument('--p0',action='store_true',help='normal strength, full development screening')
    p.add_argument('--lateral',type=float,default=0.)
    p.add_argument('--load-cost',type=float,default=.01)
    p.add_argument('--moving-bank',action='store_true')
    p.add_argument('--origin-step',type=int,default=0)
    a = p.parse_args()
    if a.mode!='human' and not (a.human and a.bank and a.dev):
        p.error('provide the frozen human and distinct train/dev banks')
    if a.mode=='context' and not a.nominal:
        p.error('provide a nominal checkpoint')
    if a.workers<1 or a.workers>64 or a.chunk<2:
        p.error('bad rollout dimensions')
    a.lr = a.lr or (1.5e-5 if a.mode=='human' else 3e-5)
    a.std = a.std or (.5 if a.mode=='human' else .25)
    a.path_cfg=cfg.checkpoint_config(a)
    return a


def as_np(net):
    return tuple(p.detach().numpy().copy() for p in net.parameters())


def export(net,path):
    p = path.with_suffix('.tmp.npz')
    np.savez(p,**{f'p{i}':v for i,v in enumerate(as_np(net))})
    p.replace(path)


def receive(pipe):
    v = pipe.recv()
    if isinstance(v,str):
        raise RuntimeError(v)
    return v


def run(opt,pipes):
    import torch as T
    from torch import nn
    T.set_num_threads(1)
    T.manual_seed(opt.seed)
    rng = np.random.default_rng(opt.seed)
    human = opt.mode=='human'
    obs,act,h1,h2 = (opt.path_cfg['width'],26,256,128) if human else (4 if opt.mode=='nominal' else 6,2,128,64)

    def mlp(n,out):
        net = nn.Sequential(nn.Linear(n,h1),nn.Tanh(),nn.Linear(h1,h2),
                            nn.Tanh(),nn.Linear(h2,out))
        return net if out==1 else nn.Sequential(*net,nn.Tanh())

    actor,critic = mlp(obs,act),mlp(obs,1)
    with T.no_grad():
        if human:
            for p,src in zip(actor.parameters(),Stage2().params):
                v=T.tensor(src)
                if p.shape!=v.shape:
                    p.zero_();p[:,:v.shape[1]].copy_(v)
                else:p.copy_(v)
            with ZipFile(DEFAULT) as z, ZipFile(BytesIO(z.read('policy.pth'))) as policy:
                ls = np.frombuffer(policy.read('archive/data/0'),'<f4')[:26]
            std = (np.exp(ls)*opt.std).astype(np.float32)
        else:
            std = np.full(2,opt.std,np.float32)
            actor[4].weight.zero_()
            actor[4].bias.zero_()
            if opt.mode=='context' and not opt.path_cfg.get('c1'):
                ck = T.load(opt.nominal,weights_only=True,map_location='cpu')
                assert ck['mode']=='nominal'
                for net,key in [(actor,'actor'),(critic,'critic')]:
                    old = mlp(4,act if key=='actor' else 1)
                    old.load_state_dict(ck[key])
                    net[0].weight.zero_()
                    net[0].weight[:,:4].copy_(old[0].weight)
                    net[0].bias.copy_(old[0].bias)
                    for j in [2,4]:
                        net[j].load_state_dict(old[j].state_dict())
                    x = T.randn((512,6))
                    diff = (net(x)-old(x[:,:4])).abs().max().item()
                    print('expanded',key,'max delta',diff)
                    assert diff<1e-5

    s = T.as_tensor(std)
    pi_opt = T.optim.Adam(actor.parameters(),lr=opt.lr,eps=1e-5)
    vf_opt = T.optim.Adam(critic.parameters(),lr=5e-4,eps=1e-5)
    step = update = 0
    best = -1e9
    if opt.resume:
        ck = T.load(opt.resume,weights_only=True,map_location='cpu')
        assert ck['mode']==opt.mode
        restart=cfg.transfer(opt,ck,actor,critic,pi_opt,vf_opt,obs)
        step,update=ck['step'],ck['update']
        if restart:
            best=ck['best']
            rng.bit_generator.state=ck['rng']
            T.set_rng_state(ck['torch_rng'])
        else:
            T.manual_seed(opt.seed)
        if opt.path_cfg.get('c1') and not restart:
            import c1signal
            c1signal.migrate(actor,critic)
        elif not opt.path_cfg.get('c2human') or restart:
            assert T.equal(ck['std'],s)
    out = opt.out
    out.mkdir(parents=True,exist_ok=True)
    if (out/'latest.pt').exists() and not opt.resume:
        raise FileExistsError('use --resume or a new directory')
    (out/'settings.json').write_text(json.dumps(vars(opt),default=str,indent=2))
    log = (out/'training.jsonl').open('a',buffering=1)
    print('start',opt.mode,step,'std',std.min(),std.max(),'workers',len(pipes))
    progress = time.perf_counter()
    n0 = step
    offset = opt.origin_step if opt.p0 else 0
    next_save = offset+((step-offset)//opt.save+1)*opt.save
    ndev=cfg.ndev() if opt.p0 else 6
    while step<opt.steps:
        gate(5,True)
        weights = as_np(actor)
        sw = 2.5 if human and step<opt.switch else 5.
        for p in pipes:
            p.send(('train',(weights,std,opt.chunk,sw)))
        data,nxt,ep,tot,sizes,timeouts = zip(*(receive(p) for p in pipes))
        b = T.from_numpy(np.stack(data))
        N,L,_ = b.shape
        step += N*L
        update += 1
        x,a = b[:,:,:obs],b[:,:,obs:obs+act]
        old_logp = -.5*b[:,:,-6]
        rewards,ends = b[:,:,-5].clone(),b[:,:,-4]
        with T.no_grad():
            values = critic(x).squeeze(-1)
            last = critic(T.from_numpy(np.stack(nxt))).squeeze(-1)
            # Time limits bootstrap from the pre-reset observation. Mask GAE across resets.
            for worker,items in enumerate(timeouts):
                for k,terminal in items:
                    assert ends[worker,k] and not b[worker,k,-3]
                    rewards[worker,k]+=.99*critic(T.as_tensor(terminal,dtype=T.float32)).item()
            adv = T.empty_like(values)
            carry = 0.
            for k in reversed(range(L)):
                mask = 1-ends[:,k]
                delta = rewards[:,k]+.99*mask*last-values[:,k]
                carry = delta+.99*.95*mask*carry
                adv[:,k] = carry
                last = values[:,k]
            returns = (adv+values).flatten()
            adv = (adv.flatten()-adv.mean())/(adv.std()+1e-8)
        x,a,old_logp = x.reshape(-1,obs),a.reshape(-1,act),old_logp.flatten()
        kl = 0.
        stopped = False
        count = 0
        for epoch in range(opt.epochs):
            perm = rng.permutation(N*L)
            for start in range(0,N*L,opt.batch):
                j = perm[start:start+opt.batch]
                value = critic(x[j]).squeeze(-1)
                loss_v = ((returns[j]-value)**2).mean()
                vf_opt.zero_grad()
                loss_v.backward()
                nn.utils.clip_grad_norm_(critic.parameters(),.5,error_if_nonfinite=True)
                vf_opt.step()
                if stopped:
                    continue
                mu = actor(x[j])
                diff = -.5*((a[j]-mu)/s).square().sum(1)-old_logp[j]
                ratio = diff.exp()
                kl = (ratio-1-diff).detach().mean().item()
                if kl>.015:
                    stopped = True
                    continue
                loss_pi = -T.min(adv[j]*ratio,adv[j]*ratio.clamp(.8,1.2)).mean()
                pi_opt.zero_grad()
                loss_pi.backward()
                nn.utils.clip_grad_norm_(actor.parameters(),.5,error_if_nonfinite=True)
                pi_opt.step()
                count += 1
        eps = np.asarray(sum(ep,[]))
        stats = dict(step=step,updates=update,kl=round(kl,5),pi_batches=count,
                     reward=float(b[:,:,-5].mean()),timeouts=sum(map(len,timeouts)),episode_rows=eps.tolist(),late_steps=int((b[:,:,-2]>1500).sum()),after60=int((b[:,:,-2]>3000).sum()),lr=pi_opt.param_groups[0]['lr'],value_loss=loss_v.item(),
                     terms=(np.sum(tot,axis=0)/(N*L)).round(5).tolist(),
                     pool=sum(sizes),completed=len(eps),speed_weight=sw,
                     train_mean=eps.mean(0).round(3).tolist() if eps.size else [],
                     max_s=float(b[:,:,-2].max()/50),
                     sps=round((step-n0)/(time.perf_counter()-progress)))
        if opt.path_cfg.get('c1'):
            cue=b[:,:,4:6].reshape(-1,2).numpy()
            stats.update(cue_min=cue.min(0).tolist(),cue_mean=cue.mean(0).tolist(),
                         cue_independent=int((abs(cue[:,0]*2.5-cue[:,1])>1e-5).sum()),
                         cue_active=int((cue!=0).any(axis=1).sum()),horizon=opt.path_cfg['horizon'])
        if opt.path_cfg.get('c2human') and step<opt.steps and (step-offset)%16384==0:
            # Independent restart checkpoints. Development is evaluated only at a block boundary.
            T.save(dict(mode=opt.mode,step=step,update=update,actor=actor.state_dict(),critic=critic.state_dict(),
                     pi_opt=pi_opt.state_dict(),vf_opt=vf_opt.state_dict(),std=s,best=best,rng=rng.bit_generator.state,
                     torch_rng=T.get_rng_state(),c2=opt.path_cfg),out/'running.tmp')
            (out/'running.tmp').replace(out/'resume.pt')
        if step>=next_save or step>=opt.steps or update==1:
            weights = as_np(actor)
            if opt.p0:
                export(actor,out/f'{step:08d}.npz')
            gate(12,True)
            results = []
            for i in range(0,ndev,N):
                group = pipes[:min(N,ndev-i)]
                for j,p in enumerate(group):
                    p.send(('eval',(weights,i+j,opt.validate,step)))
                results.extend(receive(p) for p in group)
            v = np.array(results)
            stats['dev'] = v.round(6).tolist()
            ok = (v[:,6]==0)&(v[:,2]<=50)&(v[:,3]<=0)&(abs(v[:,1]-.9)<=.09)&(v[:,5]>=4)
            score = float((v[:,0]-.2*abs(v[:,1]-.9)-.005*np.maximum(v[:,2]-50,0)
                           +2*ok+.5*(v[:,6]==0)).mean())
            if opt.p0:
                ok = v[:,7].astype(bool)
                score = float(1000*sum(ok)+10*sum(v[:,6]==0)-np.mean(abs(v[:,8])))
            if opt.path_cfg['enabled']:
                mode='passive' if human else opt.mode
                if opt.path_cfg.get('c1'):mode='revised'
                records=cfg.quick(opt.out/f'dev{step:08d}',mode)
                stats['screen']=cfg.summarize(records)
                score=cfg.scalar(stats['screen'])
            stats.update(score=score,passed=int(ok.sum()))
            improved = score>best
            best = max(best,score)
            path = out/f'{step:08d}'
            checkpoint = dict(mode=opt.mode,step=step,update=update,actor=actor.state_dict(),
                critic=critic.state_dict(),pi_opt=pi_opt.state_dict(),vf_opt=vf_opt.state_dict(),
                std=s,best=best,rng=rng.bit_generator.state,torch_rng=T.get_rng_state())
            if opt.path_cfg.get('c1'):checkpoint['c1']=dict(opt.path_cfg)
            if opt.path_cfg.get('c2human'):checkpoint['c2']=dict(opt.path_cfg)
            T.save(checkpoint,out/'writing.tmp')
            (out/'writing.tmp').replace(path.with_suffix('.pt'))
            export(actor,path.with_suffix('.npz'))
            for name in (['latest','best'] if improved else ['latest']):
                for ext in ['.pt','.npz']:
                    tmp = out/(name+'.new')
                    tmp.unlink(missing_ok=True)
                    tmp.symlink_to(path.with_suffix(ext).name)
                    tmp.replace(out/(name+ext))
            print('dev',step,'s',v[:,0].round(2),'m/s',v[:,1].round(2),
                  'gap',v[:,2].round(1),'passed',int(ok.sum()),'sps',stats['sps'],flush=True)
            next_save = offset+((step-offset)//opt.save+1)*opt.save
        print(json.dumps(stats,allow_nan=False),file=log)
        if opt.path_cfg['enabled']:
            dump(out/'progress.json',stats)
            if 'screen' in stats:
                dump(out/f'screen-{step:08d}.json',stats)
                if (out/'PRUNE').exists():break
    print('finished',step,flush=True)


def main(opt=None):
    if opt is None:opt = args()
    ctx = mp.get_context('fork')
    pipes,workers = [],[]
    for i in range(opt.workers):
        parent,child = ctx.Pipe()
        proc = ctx.Process(target=worker,args=(opt,i,child),daemon=True)
        proc.start()
        child.close()
        pipes.append(parent)
        workers.append(proc)
    try:
        run(opt,pipes)
    finally:
        for p in pipes:
            try:
                p.send(('quit',()))
            except (OSError,BrokenPipeError):
                pass
        for proc in workers:
            proc.join(timeout=2)

if __name__=='__main__':
    main()
