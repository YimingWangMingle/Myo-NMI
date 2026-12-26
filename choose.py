"""Lock a development-only selection. Never load holdout outcomes here."""
import shutil,json
from p0 import *
import sys
import p0r_conf as cfg
root=Path(sys.argv[2]).resolve()
out=root/'models'
out.mkdir(exist_ok=True)


def records(f,mode):
    r=sorted((json.loads(x.read_text()) for x in f.glob(mode+'-*/metrics.json')),key=lambda x:x['index'])
    assert [x['index'] for x in r]==list(range(cfg.ndev())) and all(x['split']=='dev' for x in r),f
    return r


def rank(rows,ref=None):
    if os.environ.get('P0R_CONFIG'):return cfg.key(cfg.summarize(rows))
    complete=[x for x in rows if x['completed']]
    def avg(k,target):
        return float(np.mean([abs(x[k]-target) for x in complete])) if complete else 1e4
    gains=[]
    if ref:
        for x,y in zip(rows,ref):
            assert x['start_sha']==y['start_sha'] and x['human']==y['human']
            if x['completed'] and y['completed'] and abs(x['speed']-y['speed'])<=.03:
                gains.append(100*(1-x['per_m']/y['per_m']))
    return [int(all(x['hard'] and not x['hinge'] and (x['gap'] or 0)<=50 for x in rows)),
            sum(x['passed'] for x in rows),sum(x['old'] for x in rows),len(complete),
            -avg('dy',0),-avg('speed',.90),float(np.mean(gains)) if gains else -1e4]


def choose(name,mode,parent,first,orig,reference=None):
    choices=[]
    def add(dev,stem):
        rows=records(dev,mode)
        key='human' if mode=='passive' else 'policy'
        assert all(r[key]==digest(stem.with_suffix('.npz')) for r in rows)
        choices.append(dict(candidate=str(stem.relative_to(root)) if stem.is_relative_to(root) else 'original',
                       rank=rank(rows,reference),path=stem))
    add(first,orig)
    for host in parent:
        for folder in sorted((root/host).glob(name+'[12]')):
            if not (folder/'complete').exists():raise RuntimeError('unfinished '+str(folder))
            for dev in sorted(folder.glob('dev[0-9]*')):
                add(dev,folder/dev.name[3:])
    selected=max(choices,key=lambda x:x['rank'])
    assert selected['rank'][0]
    for ext in ('.pt','.npz'):
        shutil.copy2(selected['path'].with_suffix(ext),out/(name+ext))
    print(name,selected['candidate'],selected['rank'])
    data=dict(name=name,selected=selected['candidate'],choices=[{k:v for k,v in x.items() if k!='path'} for x in choices],
              priority=['hardware','P0 passes','previous gate passes','completed','negative mean absolute drift (complete)',
                        'negative speed error (complete)','matched completed burden reduction, exploratory'])
    write(out/(name+'.json'),data)


if sys.argv[1]=='human':
    for key in ['A','B']:
        for j in [1,2]:assert (root/key/('human'+str(j))/'complete').exists()
    choose('human','passive',['A','B'],root/'A/baseline',D/'models/human')
    for name in ['nominal','context']:
        for ext in ('.pt','.npz'):
            shutil.copy2(D/'models'/(name+ext),out/(name+ext))
elif sys.argv[1]=='device':
    ref=records(root/'A/active','passive')
    for name,host in [('nominal','A'),('context','B')]:
        assert (root/host/(name+'1')/'complete').exists()
        choose(name,name,[host],root/host/'active',D/'models'/name,ref)
    lock=dict(files={x.name:digest(x) for x in sorted(out.glob('*')) if x.is_file() and x.name!='lock.json'},
        heldout=digest(D/'starts/heldout.npz'),input_speed=cfg.configured()['input_speed'],seed=5601,normal=[1,1],
        dynamic=[[0,1,1],[20,1,1],[50,.98,.95],[60,.98,.95],[90,.993,.9825]],
        split={'A':list(range(15)),'B':list(range(15,30))},conditions=MODES,dev_indices=list(range(cfg.ndev())),
        source={x.name:digest(x) for x in Path(__file__).parent.glob('*') if x.suffix in ('.cc','.py','.sh')},
        acceptance=dict(seconds=90,speed=[.81,.99],lateral_m=1,torque_Nm=4,slew=32,gap_mm=50,
                        hinge=0,alternations=4,required=27,falls_height=.70),
        comparison=dict(primary='sum activation squared integrated per forward metre',match=.03,min_pairs=10,bootstrap=10000))
    write(out/'lock.json',lock)
else: raise ValueError('human or device')

