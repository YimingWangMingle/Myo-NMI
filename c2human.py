"""C2 Human PPO curriculum, phase adaptation, validated rollback and resumption."""
from c2common import *
from types import SimpleNamespace
from p0r_conf import DEFAULTS, key
import train, shutil
T=R/'train'
def new_episode(worker):
    w,rng=worker.w,worker.rng
    if not hasattr(worker,'phase_tried'):
        worker.phase_tried=np.zeros(6)
        worker.phase_bad=np.zeros(6)
        worker.ids=(worker.bank['fraction']*6).astype(int)
        worker.iter_episodes=0
    risk=(worker.phase_bad+1)/(worker.phase_tried+2)
    prob=.3/6+.7*risk/risk.sum()
    bin=int(rng.choice(6,p=prob))
    idx=int(rng.choice(np.flatnonzero(worker.ids==bin)))
    worker.bin=bin;worker.start_id=int(worker.bank['source'][idx])
    assert 100<=worker.start_id<3000
    w.reset(state=worker.bank['state'][idx],history=worker.bank['history'][idx])
    worker.frame=float(worker.bank['phase'][idx])
    worker.iter_episodes+=1
    long=worker.cfg['long']
    horizon=int(rng.choice([8,25,90],p=[.65*(1-long),.35*(1-long),long]))
    if worker.iter_episodes==1 and worker.rank==0:horizon=90
    worker.max_ticks=horizon*50

def baseline():
    group=get(R/'diagnostics/baseline/summary.json')
    rows=[v for v in group if v['mode']=='passive']
    assert len(rows)==24 and all(r['human']==sha(S/'human.npz') for r in rows)
    return dict(trial=0,score=summarize(rows),file=str(S/'human.pt'),step=151552,perturb=False)
def eligible(z):
    return z['score']['passed']>=22 and z['score']['bad']==0
def params(number,best,perturb=False):
    import torch
    j=(number-1)//2
    # The even trial on host B explores the more stable P0 predecessor on two blocks.
    ck=S/'p0.pt' if number in (2,8) and not perturb else Path(best['file'])
    ckpt=torch.load(ck,weights_only=True,map_location='cpu')
    width=max(ckpt['actor']['0.weight'].shape[1],67 if number in (3,6,7,10,11,15,16) else 66)
    lr=[2e-6,7e-6,4e-6,1.1e-5,1.2e-6,8e-6,2.8e-6,5e-6][j]
    if H=='B':lr*=1.25
    if perturb:lr=9.e-7
    drift=[.6,1.2,2.,.45,1.,1.6,.8,1.2][j]
    if best['score']['completed']>best['score']['passed']+4:drift*=1.5
    if best['score']['early']>=4:lr*=.7
    schedule=dict(lateral=[12.,25.,50.,10.,35.,18.,45.,25.][j],
                  heading=[.9,2.,3.,1.5,1.,2.5,3.,1.2][j],position=drift)
    cfg=dict(DEFAULTS,**schedule)
    cfg.update(enabled=True,c2human=True,perturb=perturb,trial=number,seed=C['human_seeds'][number-1],
        train_hash=sha(path('train')),budget=C['steps_per_block'],width=width,lr=lr,
        base_step=int(ckpt['step']),std=[.16,.22,.1,.17,.12,.24,.08,.15][j],
        initial=str(ck),initial_hash=sha(ck),long=min(.80,.2+.09*j),
        workers=N,balanced=False,mode='human',horizon=90,
        version=fingerprint({n:sha(SRC/n) for n in ('c2human.py','rollouts.py','train.py','walker.py','interval.cc')}))
    return cfg

def fit(c):
    import torch
    out=T/('%02d'%c['trial'])
    j=c['base_step']+c['budget']
    trained=out/f'{j:08d}.pt'
    src=Path(c['initial'])
    assert sha(src)==c['initial_hash'] and sha(path('train'))==c['train_hash']
    if not trained.exists():
        resume=out/'resume.pt'
        args=SimpleNamespace(mode='human',out=out,human=None,nominal=None,bank=path('train'),
          dev=starts('dev'),input_speed=1.25,align=False,workers=N,chunk=512,batch=512,epochs=8,
          steps=j,save=c['budget'],validate=90,seed=c['seed'],lr=c['lr'],std=c['std'],switch=500000,
          resume=resume if resume.exists() else src,p0=True,lateral=c['lateral'],load_cost=c['load_cost'],moving_bank=True,
          origin_step=c['base_step'],path_cfg=c)
        train.main(args)
    def load(x):return torch.load(x,weights_only=True,map_location='cpu')
    prev=load(src);trained_net=load(trained)
    assert trained_net['step']==j and trained_net['c2']==c
    changes={}
    for network in ['actor','critic']:
        delta=0.
        for n,v in prev[network].items():
            a=trained_net[network][n]
            if a.shape!=v.shape:v=torch.nn.functional.pad(v,(0,a.shape[1]-v.shape[1]))
            delta+=float((a-v).square().sum())
        assert np.isfinite(delta) and delta>0
        changes[network]=delta**.5
    assert all(trained_net[k]['state'] for k in ('pi_opt','vf_opt'))
    # No first-six filtering. Score every trained block on all wide sources.
    h=trained.with_suffix('.npz')
    rows=p0.batch('wide',range(24),['passive'],out/'wide',h,{},workers=N,save='screen')
    assert len(rows)==24 and len({v['start_sha'] for v in rows})==24
    rec=dict(trial=c['trial'],score=summarize(rows),step=j,file=str(trained),sha=sha(h),pt=sha(trained),
             changes=changes,perturb=c['perturb'],ended=iso())
    return rec

def run(trials):
    import fcntl
    g=(R/'human.pid').open('a')
    fcntl.flock(g,fcntl.LOCK_EX|fcntl.LOCK_NB)
    best=baseline()
    assert not (R/'final').exists()
    for i in trials:
        budget(350,True)
        out=T/f'{i:02d}';out.mkdir(exist_ok=True)
        if (out/'result.json').exists():
            rec=get(out/'result.json')
        else:
            f=out/'config.json'
            if not f.exists():dump(f,params(i,best,eligible(best)))
            c=get(f)
            if c['perturb']:assert eligible(best)
            dump(R/'status.json',dict(host=H,at=iso(),trial=i,state='training',best=best))
            rec=fit(c);dump(out/'result.json',rec)
        if key(rec['score'])>key(best['score']):best=rec
        dump(R/'leader.json',best)
        summary=dict(at=iso(),trial=i,state='evaluated',best=best['trial'],passed=rec['score']['passed'],
                     completed=rec['score']['completed'],early=rec['score']['early'],med=rec['score']['med'])
        dump(R/'status.json',summary)
        with (R/'progress.jsonl').open('a') as f:f.write(json.dumps(summary,default=lambda a:a.item())+'\n')
        if eligible(best) and rec['perturb']:break
        if (R/'PAUSE').exists():break
    dump(R/'human-finished.json',dict(at=iso(),qualified=eligible(best),best=best))
if __name__=='__main__':run([int(x) for x in sys.argv[1:]] or list(range(1 if H=='A' else 2,17,2)))
