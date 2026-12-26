"""Immutable trial and quick-screen contracts."""
from p0r_auto import *
from p0r_conf import *
import p0
r=root()
host=os.environ['H']
models=Path(os.environ['PREBASE'])/'jobs/models'
def candidate(settings,initial,human=None):
    c=dict(DEFAULTS,**settings)
    assert c['budget']%16384==0 and c['step_save']==16384
    c.update(code=version(),bank_sha=sha(starts('train')),dev_sha=sha(starts('dev')),wide_sha=sha(starts('wide')),
             initial_sha=sha(initial))
    if human:c['human_sha']=sha(human)
    c['id']=fingerprint(c)[:20]
    c.update(initial=str(initial))
    if human:c['human']=str(human)
    return c
def materialize(c):
    p=r/'trials'/c['id'];p.mkdir(parents=True,exist_ok=True)
    file=p/'trial.json'
    if file.exists():assert get(file)==c
    else:dump(file,c)
    return p
def launch(p):
    gate(55,True)
    c=get(p/'trial.json')
    env=dict(os.environ,P0R_EVAL_ID=c['id'])
    with (p/'training.log').open('a') as f:
        print(iso(),'starting',c['id'],file=f,flush=True)
        args=['bash',str(BASE/'fit.sh'),'--trial',str(p/'trial.json')]
        if c.get('policy_std') is not None:
            recipe=BASE/('p0r_support.py' if c.get('support_sha') else 'p0r_late.py')
            args=[sys.executable,str(recipe),str(p/'trial.json')]
        return sp.Popen(args,stdout=f,stderr=sp.STDOUT,env=env)
def screens(p):
    c=get(p/'trial.json')
    return [get(f) for f in sorted(p.glob('screen-*.json'))]
def best_quick(p):
    return max(screens(p),key=lambda e:key(e['screen']))
def evaluate(dest,split,modes,human,policies,speed=1.25,full=False,indices=None):
    gate(45,True)
    if indices is None:
        with np.load(starts(split)) as b:indices=list(range(len(b['source'])))
    ident=dict(split=split,indices=list(indices),modes=modes,human=sha(human),policies={k:sha(v) for k,v in policies.items()},
        speed=speed,code=version(),bank=sha(starts(split)),full=full)
    os.environ['P0R_EVAL_ID']=fingerprint(ident)
    if (dest/'identity.json').exists():assert get(dest/'identity.json')==ident
    else:dump(dest/'identity.json',ident)
    if (dest/'summary.json').exists():return get(dest/'summary.json')
    return p0.batch(split,indices,modes,dest,human,policies,speed=speed,save=True if full else 'screen')
def fixed(host):
    return candidate({'width':65 if host=='A' else 66},models/'human.pt')

