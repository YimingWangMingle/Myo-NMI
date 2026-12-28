"""Incremental private TAR volumes, stored traces already compressed with DEFLATE."""
from h2core import *
from h2plan import tasks
import fcntl, tarfile, zipfile

OUT=ROOT/'archive'
OUT.mkdir(exist_ok=True)
def streamsha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(4<<20),b''):h.update(block)
    return h.hexdigest()
def volume(name,files):
    p=OUT/(name+'.tar')
    idx=p.with_suffix('.index.json')
    names=sorted(str(x.relative_to(ROOT)) for x in files)
    if idx.exists():
        meta=get(idx)
        assert list(meta['files'])==names and streamsha(p)==meta['sha']
        return
    tmp=p.with_suffix('.part')
    hashes={}
    with tarfile.open(tmp,'w') as f:
        for n in names:
            x=ROOT/n
            assert x.is_file() and not x.is_symlink()
            hashes[n]=streamsha(x)
            f.add(x,arcname=n,recursive=False)
    tmp.replace(p)
    put(idx,dict(sha=streamsha(p),bytes=p.stat().st_size,files=hashes))
def pack(end=False):
    seen=set()
    for idx in OUT.glob('episodes*.index.json'):
        meta=get(idx)
        p=OUT/idx.name.replace('.index.json','.tar')
        assert p.stat().st_size==meta['bytes']
        seen.update(n.split('/')[2] for n in meta['files'])
    ts={t['id']:t for t in tasks()}
    while True:
        ids=sorted(x.parent.name for x in (R/'runs').glob('*/ok') if x.parent.name not in seen)
        while len(ids)>=24 or (end and ids):
            block=ids[:24]
            files=[]
            for key in block:
                p=R/'runs'/key
                r=get(p/'metrics.json')
                assert (p/'ok').read_text()==sha(p/'metrics.json') and r['key']==ts[key]['key']
                assert r['trace_sha']==sha(p/'trace.npz')
                files.extend(p/n for n in ('ok','metrics.json','trace.npz'))
            volume('episodes-%s-%04d'%(H,len(seen)),files)
            seen.update(block)
            ids=ids[24:]
            print(H,'packed',len(seen),flush=True)
        if end:break
        if (R/'pack.end').exists() or (ROOT/'STOP').exists():end=True
        else:time.sleep(90)

def final():
    pack(True)
    data=[x for d in (R,S,ROOT/'logs') for x in d.rglob('*') if x.is_file()
          and 'runs' not in x.parts and 'foreign' not in x.parts and 'combined' not in x.parts
          and 'report' not in x.parts and not x.name.endswith(('.lock','.part')) and x.name!='archive.log']
    data += [p for p in SRC.iterdir() if p.suffix in ('.py','.cc','.sh','.so','.json','.md')]
    volume('support-'+H,data)
    paths=set()
    out=[]
    for idx in sorted(OUT.glob('*.index.json')):
        item=get(idx)
        path=idx.with_name(idx.name.replace('.index.json','.tar'))
        assert streamsha(path)==item['sha']
        out.extend([f"{item['sha']}  {path.name}",f"{streamsha(idx)}  {idx.name}"])
        for k in item['files']:
            assert k not in paths
            paths.add(k)
    assert len([n for n in paths if n.endswith('/trace.npz') and '/runs/' in n])==len(get(R/f'records-{H}.json'))
    put(OUT/'SHA256SUMS','\n'.join(out)+'\n')
    print('archive',H,len(paths),sha(OUT/'SHA256SUMS'))
if __name__=='__main__':
    with (OUT/'lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        {'stream':pack,'finish':final}[sys.argv[1]]()

