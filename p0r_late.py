"""Explicit exploration-scale warm starts to reach late training states."""
from p0r_trial import *
def late_args(file):
    import torch as T
    args=args_from_config(file)
    c=get(file)
    parent=Path(args[args.index('--resume')+1])
    assert c['mode']=='human' and c.get('policy_std') in (.125,.25,.5)
    assert c['sampler_sha']==sha(Path(__file__))
    std=c['policy_std']
    args.extend(['--std',str(std)])
    if parent.parent.resolve()==file.parent.resolve():return args
    # Only the recorded fixed exploration scale changes. Keep the parent immutable.
    from human import DEFAULT
    from io import BytesIO
    from zipfile import ZipFile
    with ZipFile(DEFAULT) as z,ZipFile(BytesIO(z.read('policy.pth'))) as weights:
        ls=np.frombuffer(weights.read('archive/data/0'),'<f4')[:26]
    ck=T.load(parent,map_location='cpu',weights_only=True)
    assert ck['step']==c['base_step']
    old=ck['std'].clone()
    ck['std']=T.as_tensor((np.exp(ls)*std).astype(np.float32))
    initial=file.parent/'warm'/'human.pt'
    initial.parent.mkdir(exist_ok=True)
    if not initial.exists():
        tmp=initial.with_suffix('.tmp')
        T.save(ck,tmp);tmp.replace(initial)
    new=T.load(initial,map_location='cpu',weights_only=True)
    assert T.equal(ck['std'],new['std'])
    for k in ('actor','critic'):
        assert all(T.equal(v,new[k][p]) for p,v in ck[k].items())
    dump(initial.with_suffix('.json'),dict(parent=sha(parent),checkpoint=sha(initial),old=old.tolist(),new=new['std'].tolist(),
        unchanged_actor_critic=True,optimizer='uniform reset on warm start'))
    args[args.index('--resume')+1]=str(initial)
    dump(file.parent/f'command-{ck["step"]}.json',args)
    return args
if __name__=='__main__':
    file=Path(sys.argv[1]).resolve()
    gate(45,True)
    a=late_args(file);os.environ['P0R_CONFIG']=str(file)
    os.execv(sys.executable,[sys.executable,str(BASE/'train.py')]+a)

