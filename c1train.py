"""C1 staged PPO. Each new stage restores both optimizers and has its own sampler seed."""
import os,sys,time,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import p0, train
from p0r_auto import sha,get,dump,iso
from p0r_conf import DEFAULTS,starts,summarize,key
from c1prepare import R,S,N,commit_protocol
from c1signal import BASE,STAGE
T=R/'train'
def options(stage):
    assert 1<=stage<=6 and N>=1
    # Balance sample count exactly on machines with different CPU quotas.
    workers=max(i for i in (1,2,4,8) if i<=N)
    seed,lr,std,cost,progress=(7101,3e-5,.10,.15,.3) if p0.HOST=='A' else (8101,6e-5,.14,.25,.55)
    multiplier=[1,1,.8,.6,.45,.35][stage-1]
    lr*=multiplier
    ck=S/'old-context.pt' if stage==1 else T/f'{BASE+(stage-1)*STAGE:08d}.pt'
    horizon=[30,60,90,90,90,90][stage-1]
    seed+=501*stage
    cfg=dict(DEFAULTS,c1=True,enabled=True,width=6,mode='context',base_step=BASE,
        budget=STAGE,step_save=STAGE,horizon=horizon,position=.25,lateral=6.,balanced=True,
        lr=lr,workers=workers,seed=seed,load_cost=cost,progress_weight=progress,
        human_sha=sha(S/'human.npz'),initial_sha=sha(ck),bank_sha=sha(starts('train')),
        scale=.05,stage=stage,policy_std=std)
    return SimpleNamespace(mode='context',out=T,human=S/'human.npz',nominal=None,bank=starts('train'),
        dev=starts('dev'),input_speed=1.25,align=False,workers=workers,chunk=4096//workers,
        batch=512,epochs=10,steps=BASE+stage*STAGE,save=STAGE,validate=90,seed=seed,lr=lr,std=std,
        switch=500000,resume=ck,p0=True,lateral=cfg['lateral'],load_cost=cost,moving_bank=False,
        origin_step=BASE,path_cfg=cfg)
def stages(n):
    commit_protocol()
    T.mkdir(exist_ok=True)
    assert 1<=n<=6
    for j in range(1,n+1):
        opt=options(j)
        path=T/('stage-%d.json'%j)
        ck=T/f'{opt.steps:08d}.pt'
        if path.exists():
            assert get(path)['cfg']==opt.path_cfg
        else:dump(path,dict(at=iso(),cfg=opt.path_cfg))
        complete=T/f'finished-{j}.json'
        if complete.exists():
            assert sha(ck)==get(complete)['pt'] and sha(ck.with_suffix('.npz'))==get(complete)['npz']
            continue
        if ck.exists():raise RuntimeError('interrupted checkpoint found, verify before resuming')
        if (T/'STOP').exists():return
        now=time.monotonic()
        print('begin',iso(),j,opt.steps,opt.path_cfg['horizon'],flush=True)
        train.main(opt)
        logs=[json.loads(s) for s in (T/'training.jsonl').read_text().splitlines()]
        recent=[l for l in logs if opt.steps-STAGE<l['step']<=opt.steps]
        assert len(recent)==8 and sum(l['cue_independent'] for l in recent)>0
        summary=get(T/f"screen-{opt.steps:08d}.json")['screen']
        assert summary['n']==6
        dump(complete,dict(at=iso(),pt=sha(ck),npz=sha(ck.with_suffix('.npz')),duration=time.monotonic()-now,
           summary=summary,steps=STAGE,independent=sum(l['cue_independent'] for l in recent),
           active=sum(l['cue_active'] for l in recent)))
        print('done',iso(),j,summary,flush=True)
if __name__=='__main__':stages(int(sys.argv[1]))

