"""Choose the destination for new Bare evaluations before sampling. Never modify an existing archive."""
from host_gate import require_worker
require_worker()
import re,tempfile
from basis import *
import block,tasks,supervisor
from selector import inspect_failures
from tasks import Q,OUT,LOG,check
original=block.validate_candidate
def expected():
    return {f'full/2-{i:02}.npz' for i in range(24)}|{
        f'screen/{s}/{k}/2-{i:02}.npz' for s in P['screen_seconds'] for k in ['train','dev'] for i in P['screen_'+k]}
def save_one(p,q):
    # This may also run on a partially copied batch after an interrupted transfer.
    h=sha(p)
    q.parent.mkdir(exist_ok=True,parents=True)
    if not q.exists():
        with atomic(q) as f:
            with p.open('rb') as r:shutil.copyfileobj(r,f)
    assert not q.is_symlink() and q.is_file() and sha(q)==h
def commit(root,folder,exclude):
    for f in sorted(root.rglob('*'),key=lambda p:(p.name=='result.json',p.as_posix())):
        if not f.is_file() or f.suffix=='.pulse':continue
        k=f.relative_to(root).as_posix()
        if k not in exclude:save_one(f,folder/k)
def receipt(ack,manifest):
    return (isinstance(ack,dict) and ack.get('scope')=='A1-R' and ack.get('host')=='A' and
        all(ack.get(k)==manifest[k] for k in ('candidate','transfer','policy','files')) and ack.get('verified')==['Mac','B'])
def deliver(tmp,folder,wh,name,smoke=False):
    assert H=='A' and (re.fullmatch(r'cycle-A-[0-9]{5}',name) or smoke and re.fullmatch(r'probe-[0-9]{16,20}',name))
    assert len(expected())==48 and tmp.parent.parent.parent==Path('/dev/shm') and tmp.parent.name=='candidates'
    keys=expected() if not smoke else {f'screen/5/train/2-{P["screen_train"][0]:02}.npz'}
    assert tmp.name==name and tmp.parent.parent.name.startswith('a1r-'+ROOT.name+'-')
    files={}
    for k in sorted(keys):
        f=tmp/k
        packet=read(f.with_suffix('.json'))
        assert not f.is_symlink() and packet['archive']==sha(f) and packet['policy']==wh and packet['cid']==2
        files[k]=packet['archive']
    tx=tmp.parent.parent.name
    # A fresh batch may have to traverse two separate links. The receipt, never the timer, decides success.
    require_worker('A')
    t=time.time();limit=min(t+(225 if smoke else 660),read('inputs/lease.json')['stop']-300)
    if limit<=t+15:return set()
    manifest=dict(scope='A1-R',host='A',candidate=name,policy=wh,transfer=tx,files=files,at=t,until=limit,
        inputs=sha('inputs.lock.json'),schema=sha('src/direct_store.py'),smoke=smoke)
    token=Q/'received'/(tx+'.json')
    assert not token.exists()
    put(LOG/'inflight.json',manifest)
    try:
        while time.time()<limit:
            if (ROOT/'STOP').exists():break
            if token.exists():
                if receipt(read(token),manifest):
                    save_one(token,folder/'direct-receipt.json')
                    return keys
                break
            time.sleep(2)
        return set()
    finally:put(LOG/'inflight.json',dict(scope='A1-R',host='A',transfer=tx,closed=time.time()))
def buffer():
    return tempfile.TemporaryDirectory(dir='/dev/shm',prefix='a1r-'+ROOT.name+'-')
def evaluate_new(name,c,folder,condition_id=None,prefix='full',screen=True):
    ordinary=(H=='A' and c['mode']=='bare' and condition_id is None and prefix=='full' and screen and
              re.fullmatch(r'cycle-A-[0-9]{5}',name) and folder==OUT/'candidates'/name)
    if (not ordinary or any((folder/p).exists() for p in ('screen','full','direct-receipt.json'))
        or not Path('/dev/shm').is_dir() or shutil.disk_usage('/dev/shm').free<2*2**30 or pressure()['free_MiB']<3600):
        return original(name,c,folder,condition_id,prefix,screen)
    assert tasks.OUT==block.OUT==OUT
    with buffer() as temp:
        root=Path(temp);stage=root/'candidates'/name
        try:
            # The exact same evaluator, scoring functions, file formats and checks. Only the output directory differs.
            try:
                tasks.OUT=block.OUT=root
                result=original(name,c,folder,condition_id,prefix,screen)
            finally:tasks.OUT=block.OUT=OUT
            inspect_failures(stage/'full',2)
            skip=set()
            if not result['score']['passed']:
                skip=deliver(stage,folder,result['sha'],name)
            commit(stage,folder,skip)
            assert read(folder/'full/result.json')==result
            return result
        except BaseException:
            # Disconnection, stop, or an evaluation exception retains every available file on the worker.
            commit(stage,folder,set())
            raise
def cached(folder,cid):
    path=folder/'diagnosis.json'
    if cid==2 and (folder.parent/'direct-receipt.json').exists() and path.exists():
        ack=read(folder.parent/'direct-receipt.json')
        assert ack['files'].keys()==expected() and ack['policy']==sha(folder.parent/'latest.npz')
        assert all(ack['files'][k]==read((folder.parent/k).with_suffix('.json'))['archive'] for k in expected())
        return read(path)
    return inspect_failures(folder,cid)
def install():
    if H=='A':
        assert block.validate_candidate in (original,evaluate_new)
        block.validate_candidate=evaluate_new
        supervisor.inspect_failures=cached
def probe():
    assert H=='A'
    check()
    name='probe-'+str(time.time_ns());folder=OUT/'storage-probes'/name
    wh=sha(T/'latest.npz');i=P['screen_train'][0]
    with buffer() as tmp:
        stage=Path(tmp)/'candidates'/name;test=f'screen/5/train/2-{i:02}.npz'
        p=stage/test;p.parent.mkdir(parents=True)
        r=tasks.simulate(2,i,p,5,None,T/'latest.npz','train')
        assert r['split']=='train' and r['ticks']<=250
        block.trajectory(r,p,T/'latest.npz')
        put(p.with_suffix('.json'),r)
        skip=deliver(stage,folder,wh,name,True)
        commit(stage,folder,set())
        assert skip=={test} and sha(folder/test)==r['archive']
        print(name,'training probe verified',r['nsub'])
if __name__=='__main__' and sys.argv[1:]==['probe']:probe()
