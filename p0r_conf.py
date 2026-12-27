"""Common model dimensions, screening rules, path features and fair selection."""
import numpy as np,os,math,json
from pathlib import Path
from p0r_auto import get,sha,BASE,root,gate,fingerprint
DEFAULTS=dict(seed=5601,mode='human',width=65,base_step=118784,budget=65536,step_save=16384,
    lr=1.5e-5,position=.5,lateral=80.,heading=0.,horizon=30,bank_ratio=0.,input_speed=1.25,
    smooth=.02,load_cost=.01,workers=8,save_full=False,switch=500000,balanced=False)
def configured():
    f=os.environ.get('P0R_CONFIG')
    return dict(DEFAULTS,**(get(Path(f)) if f else {}))
def dimension(w,width):
    raw=w.h.observe(w.d,w.target)
    if width==65:return raw
    assert width in (66,67,69)
    ey=w.d.body('pelvis').xpos[1]-w.line_y
    extra=[np.tanh(ey)]
    if width>=67:extra.append(np.tanh(4*w.path_vy))
    if width==69:
        valid=len(w.course)==51
        theta=0.
        if valid:
            x,y=w.course[-1]
            x0,y0=w.course[0]
            theta=np.arctan2(y-y0,max(x-x0,.45))
        extra.extend([theta,float(valid)])
    return np.concatenate((raw,np.asarray(extra,dtype=np.float32))).astype(np.float32,copy=False)
def version():
    return fingerprint({f.name:sha(f) for f in BASE.iterdir() if f.name in (
        'train.py','walker.py','rollouts.py','p0.py','interval.cc','p0r_conf.py','fit.sh','choose.py')})
def starts(split):
    if split in ('wide','blind','c1test'):return root()/'starts'/(split+'.npz')
    return Path(os.environ['DELIVERY'])/'starts'/(split+'.npz')
def ndev():
    with np.load(starts('dev')) as z:return len(z['source'])
def hard(row):
    return (not row['hard'] or bool(row['hinge']) or (row['completed'] and (row['gap'] or 0)>50))
def summarize(rows):
    full=[v for v in rows if v['completed']]
    def avg(key):return float(np.mean([r[key] for r in full])) if full else None
    def q(key,f):return float(np.quantile([r[key] for r in full],f)) if full else None
    return dict(n=len(rows),bad=sum(hard(r) for r in rows),passed=sum(r['passed'] for r in rows),old=sum(r['old'] for r in rows),
        completed=len(full),falls=sum(r['fall'] for r in rows),early=sum(r['fall'] and r['seconds']<5 for r in rows),
        speed=avg('speed'),med=q('abs_dy',.5),p90=q('abs_dy',.9),peak=q('peak_dy',.9),mean_y=avg('dy'),
        error=float(np.mean([abs(r['speed']-.90) for r in full])) if full else None,
        burden=avg('per_m'),seconds=float(np.mean([r['seconds'] for r in rows])))
def key(s):
    return (int(s['bad']==0),s['passed'],s['completed'],*(-s[q] if s[q] is not None else -1e6 for q in ('med','p90','error')))
def scalar(s):
    return float(-1e5*s['bad']+100*s['passed']+s['completed']+.8/(1+(s['med'] if s['med'] is not None else 1e6))+.01*s['seconds']/90)
def quick(path,mode='passive'):
    rows=[get(p) for p in sorted(path.glob(mode+'-*/metrics.json'))]
    assert len(rows)==ndev() and all(v['split']=='dev' for v in rows)
    return rows
def checkpoint_config(opt):
    c=configured()
    if not os.environ.get('P0R_CONFIG'):
        return dict(c,width=65,horizon=30,position=0.,bank_ratio=.7 if opt.moving_bank else 0.,enabled=False)
    assert c['mode']==opt.mode and c['width'] in (65,66,67,69) and c['input_speed']==opt.input_speed
    assert c['base_step']+c['budget']==opt.steps and c['step_save']==opt.save
    assert opt.switch==c['switch'] and opt.lr==c['lr'] and opt.seed==c['seed']
    assert opt.load_cost==c['load_cost'] and opt.lateral==c['lateral'] and c['horizon'] in (30,60,90)
    assert opt.validate==90 and opt.p0 and c['workers']==opt.workers
    return dict(c,enabled=True)
def load_net(net,state,width):
    import torch as T
    old=state['0.weight'].shape[1]
    if width>old:
        assert 65<=old<width and width in (66,67,69)
        params={k:v.clone() for k,v in state.items()}
        params['0.weight']=T.nn.functional.pad(state['0.weight'],(0,width-old))
        net.load_state_dict(params)
        x=T.tensor(np.load(starts('dev'))['obs'],dtype=T.float32)
        x=T.nn.functional.pad(x,(0,old-x.size(1)))
        y=x
        for i in (0,2,4):
            y=T.nn.functional.linear(y,state[f'{i}.weight'],state[f'{i}.bias'])
            if i!=4 or len(net)>5:y=T.tanh(y)
        delta=(net(T.nn.functional.pad(x,(0,width-old)))-y).abs().max().item()
        print('expand',old,width,'max error',delta)
        assert delta<1.e-5
    else:net.load_state_dict(state)
def transfer(opt,ck,actor,critic,pi,vf,width):
    import torch as T
    cfg=opt.path_cfg
    for net,k in ((actor,'actor'),(critic,'critic')):load_net(net,ck[k],width)
    restart=opt.resume.parent.resolve()==opt.out.resolve()
    if restart or not cfg['enabled']:
        pi.load_state_dict(ck['pi_opt']);vf.load_state_dict(ck['vf_opt'])
    else:
        assert ck['step']==cfg['base_step']
    if cfg['enabled']:
        for g in pi.param_groups:g['lr']=opt.lr
        assert all(g['lr']==cfg['lr'] for g in pi.param_groups)
        assert all(g['lr']==.0005 for g in vf.param_groups)
        print('restart' if restart else 'warm/reset optimizers',pi.param_groups[0]['lr'],vf.param_groups[0]['lr'])
    return restart or not cfg['enabled']
def args_from_config(file):
    import torch as T
    from p0r_auto import dump
    file=Path(file).resolve()
    c=get(file);out=file.parent
    mode=c['mode'];d=Path(os.environ['DELIVERY']);orig=Path(os.environ['PREBASE'])/'jobs/models'
    res=out/'latest.pt'
    if not res.exists():res=Path(c['initial'])
    assert sha(c['initial'])==c['initial_sha'] and c['code']==version()
    assert sha(starts('train'))==c['bank_sha'] and sha(starts('dev'))==c['dev_sha']
    ck=T.load(res,weights_only=True,map_location='cpu')
    assert c['base_step']<=ck['step']<=c['base_step']+c['budget']
    args=[mode,str(out),'--resume',str(res),'--p0','--validate','90','--chunk','512','--batch','512',
        '--origin-step',str(c['base_step']),'--steps',str(c['base_step']+c['budget']),'--save',str(c['step_save']),
        '--bank',str(starts('train')),'--dev',str(starts('dev')),'--human',str(c.get('human',orig/'human.npz')),
        '--nominal',str(orig/'nominal.pt')]
    for k in ('input_speed','lr','seed','workers','switch','lateral','load_cost'):
        args+=['--'+k.replace('_','-'),str(c[k])]
    if c['bank_ratio']>0:args.append('--moving-bank')
    if c.get('human_sha'):assert sha(c['human'])==c['human_sha']
    dump(out/f'command-{ck["step"]}.json',args)
    return args
if __name__=='__main__':
    import sys
    if sys.argv[1]=='train':
        gate(30,True)
        args=args_from_config(sys.argv[2])
        os.environ['P0R_CONFIG']=str(Path(sys.argv[2]).resolve())
        os.execv(sys.executable,[sys.executable,str(BASE/'train.py')]+args)

