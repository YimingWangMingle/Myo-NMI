"""Separate the new, bulky search traces from the durable training state on A."""
from host_gate import require_worker
require_worker()
import os,re,time,shutil,tempfile,hashlib
from pathlib import Path
from basis import ROOT,sha,read,put,pressure,H
from direct_store import save_one,commit
from tasks import Q,OUT,LOG,check
def traced(k):
    return re.fullmatch(r"search/(?:(?:start-\d{2}|(?:fit|plus)-\d{3})\.(?:json|npz)|(?:probe|validation|admission|reserve)\.(?:npz|ready|json))",k) is not None

def accepted(ack,m):
    return all(ack.get(k)==v for k,v in m.items()) and ack.get('verified')==['Mac','B'] and ack.get('backing')=='cold/search/'+m['candidate']+'/'+m['transfer']

def hand_over(stage,folder,probe=False):
    require_worker('A');check()
    name=folder.name;tx=stage.parent.parent.name
    assert name==stage.name and re.fullmatch('probe-[0-9]{16,20}' if probe else 'cycle-A-[0-9]{5}',name)
    assert stage==Path('/dev/shm',tx,'candidates',name) and tx.startswith('a1r-study-'+ROOT.name+'-')
    files={p.relative_to(stage).as_posix():sha(p) for p in sorted((stage/'search').glob('*')) if p.is_file() and not p.is_symlink() and traced(p.relative_to(stage).as_posix())}
    if not probe:
        assert all(f'search/{t}-{k:03d}.{ext}' in files for t in ('plus','fit') for k in range(88) for ext in ('npz','json'))
        assert len(files)>=383
    else:assert len(files)==1
    t=time.time();limit=min(t+255.,read('inputs/lease.json')['stop']-300)
    if limit<=t+20:return set()
    doc=dict(scope='A1-R',host='A',candidate=name,transfer=tx,files=files,until=limit,at=t,
             inputs=sha('inputs.lock.json'),schema=sha(__file__),probe=probe,parent=sha(stage/'search/summary.json'))
    reply=Q/'received'/(tx+'.json')
    assert not reply.exists()
    put(LOG/'search-transfer.json',doc)
    try:
        while time.time()<limit and not (ROOT/'STOP').exists():
            if reply.is_file():
                if accepted(read(reply),doc):
                    save_one(reply,folder/'search-receipt.json')
                    return set(files)
                break
            time.sleep(2.)
        return set()
    finally:put(LOG/'search-transfer.json',dict(closed=True,transfer=tx))
def staged(run,folder,path,c):
    if H!='A' or folder.parent!=OUT/'candidates' or not re.fullmatch('cycle-A-[0-9]{5}',folder.name):return run(folder,path,c)
    assert c['split']=='train' and c['mode']=='bare' and c['trainable']=='human'
    require_worker('A');check()
    stamp=folder/'search-receipt.json'
    if stamp.is_file():
        ack=read(stamp)
        assert ack['candidate']==folder.name and ack['verified']==['Mac','B']
        if (folder/'search/summary.json').is_file():
            assert ack['parent']==sha(folder/'search/summary.json')
    cache=folder/'pending-search.json'
    # A hard process interruption may leave a live tmpfs directory. Resume in place.
    if cache.is_file():
        info=read(cache)
        root=Path(info['tmp'])
        assert root.parent==Path('/dev/shm') and root.name.startswith('a1r-study-'+ROOT.name+'-')
        assert info['candidate']==folder.name and info['model']==sha(path)
        if info.get('done'):return run(folder,path,c)
        if not root.is_dir():
            if (folder/'search/summary.json').exists():return run(folder,path,c)
            if stamp.exists():raise RuntimeError('reconcile search receipt with retained backup before restart')
            return run(folder,path,c)
        assert not root.is_symlink() and root.stat().st_uid==os.getuid()
    elif ((folder/'search').exists() or pressure()['free_MiB']<3600 or
          not Path('/dev/shm').is_dir() or shutil.disk_usage('/dev/shm').free<2*2**30):
        return run(folder,path,c)
    else:
        root=Path(tempfile.mkdtemp(prefix='a1r-study-'+ROOT.name+'-',dir='/dev/shm'))
        info=dict(tmp=str(root),candidate=folder.name,model=sha(path))
        put(cache,info)
    stage=root/'candidates'/folder.name
    try:
        rec=run(stage,path,c)
        if stamp.exists():
            ack=read(stamp);assert ack['parent']==sha(stage/'search/summary.json')
            for k,h in ack['files'].items():assert traced(k) and sha(stage/k)==h
            skip=set(ack['files'])
        else:skip=hand_over(stage,folder)
    except BaseException:
        commit(stage,folder,set())
        raise
    # Copy summary last. Do not discard even temporary bytes before verifying the durable copy.
    def keep_key(f):return (f.name=='summary.json',str(f))
    for p in sorted(stage.rglob('*'),key=keep_key):
        key=p.relative_to(stage).as_posix()
        if p.is_file() and key not in skip:save_one(p,folder/key)
    assert read(folder/'search/summary.json')==read(stage/'search/summary.json') and rec['proposal']==sha(folder/'search/initial.npz')
    put(cache,dict(info,done=True,buffered=len(skip)))
    # Only the per-attempt tmpfs scratch is disposable. Neither historical files nor persistent caches are touched.
    assert root.resolve()==root and root.parent==Path('/dev/shm') and root.name.startswith('a1r-study-'+ROOT.name+'-')
    shutil.rmtree(root)
    return rec

def probe_only():
    require_worker('A')
    with tempfile.TemporaryDirectory(prefix='a1r-study-'+ROOT.name+'-',dir='/dev/shm') as td:
        name='probe-'+str(time.time_ns());stage=Path(td,'candidates',name)
        folder=OUT/'storage-probes'/name;folder.mkdir(parents=True,exist_ok=False)
        f=stage/'search/start-00.json'
        f.parent.mkdir(parents=True,exist_ok=True)
        put(f,dict(test='transfer',at=time.time()));put(stage/'search/summary.json',dict(sample=sha(f)))
        sent=hand_over(stage,folder,True)
        commit(stage,folder,set())
        assert sent=={'search/start-00.json'} and sha(f)==sha(folder/'search/start-00.json')
        print(name,'training search transfer verified',flush=True)
if __name__=='__main__':
    import sys
    if sys.argv[1:]==['probe']:probe_only()
    else:raise SystemExit(2)
