"""Incremental private snapshots. Final archives are verified byte-by-byte on both ends."""
import argparse, fcntl, json, os, shutil, sys, subprocess as sp, time
from pathlib import Path
from h1bridge import read, put, digest, stamp, O, HOSTS, R, event
import h1bridge as bridge
D=Path('archive')
def files(final):
    for base in ['seed','results','src','logs','delivery']:
        for f in Path(base).rglob('*'):
            if not f.is_file() or f.is_symlink() or any(x.startswith('.') for x in f.parts):continue
            if '__pycache__' in f.parts or f.suffix in ('.lock','.tmp','.writing','.part','.so','.pyc','.copy'):continue
            if base=='src' and f.suffix not in ('.md','.py','.sh','.cc','.json','.toml','.txt'):continue
            if base=='logs' and f.stem not in ('train','watch','preflight','render','smoke','baseline','preview','tests','accept'):continue
            if base=='results':
                if 'rounds' in f.parts and not (Path(*f.parts[:3])/'node.json').is_file():continue
                if f.parts[1] in ('inbox','controls','scratch'):continue
                if f.parts[1] in ('previews','media') and not (f.parent/'video_manifest.json').is_file():continue
                if f.parts[1]=='recheck' and not (Path(*f.parts[:3])/'verdict.json').is_file():continue
                if f.suffix=='.pt' and f.parent.name=='checkpoints' and not f.with_suffix('.sha.json').is_file():continue
            yield f
def cache_key(f):
    s=f.stat()
    return [s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns]
def create(final=False):
    lock=Path('cache/archive.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX)
    D.mkdir(exist_ok=True)
    if final: assert (R/'confirmed.json').exists() and (R/'controls/STOP').exists()
    cache=Path('cache/archive.json')
    old=read(cache) or {}
    manifest={};total=0;idx={}
    for f in sorted(files(final)):
        k=str(f);z=D/f
        z.parent.mkdir(exist_ok=True,parents=True)
        v=cache_key(f)
        if not final and k in old and old[k][0]==v and z.is_file():
            dg=old[k][1]
        else:
            # Only immutable large data files use hard links. Append-only logs are copied.
            tmp=z.with_name('.'+z.name+'.partial')
            if tmp.exists():tmp.unlink()
            if f.suffix in ('.pt','.npz','.mp4','.zip','.jpg','.png') and f.parts[0]!='src':
                os.link(f,tmp)
            else:shutil.copy2(f,tmp)
            if z.exists() and os.path.samefile(tmp,z):tmp.unlink()
            else:tmp.replace(z)
            dg=digest(z)
            if final:assert dg==digest(f)
        total+=z.stat().st_size
        idx[k]=[cache_key(f),dg]
        manifest[k]=dg
    put(cache,idx)
    meta=dict(generated=stamp(),host=os.environ['H'],files=len(manifest),bytes=total,
              state=read(R/'status.json'),final=final)
    put(D/'snapshot.json',meta)
    manifest['snapshot.json']=digest(D/'snapshot.json')
    tmp=D/'.SHA256SUMS.tmp'
    tmp.write_text(''.join(v+'  '+k+'\n' for k,v in sorted(manifest.items())))
    tmp.replace(D/'SHA256SUMS')
    print(json.dumps(dict(count=len(manifest),size=total,digest=digest(D/'SHA256SUMS'))))
def verify(base,cache,expected,final):
    assert digest(base/'SHA256SUMS')==expected['digest']
    prev=read(cache) or {};n=0;record={}
    for row in (base/'SHA256SUMS').read_text().splitlines():
        dg,k=row.split('  ',1)
        assert '..' not in Path(k).parts and not Path(k).is_absolute()
        f=base/k
        assert not f.is_symlink()
        key=cache_key(f)
        if final or prev.get(k)!=[key,dg]:
            if digest(f)!=dg:raise ValueError('SHA mismatch for '+k)
        record[k]=[key,dg];n+=1
    assert n==expected['count']
    put(cache,record)
    return n
def fetch(h,final=False):
    target=Path('Results')/h;target.mkdir(exist_ok=True,parents=True)
    lock=(O/(h+'.backup.lock')).open('a')
    fcntl.flock(lock,fcntl.LOCK_EX)
    cmd='export H='+h+' && . src/h1env.sh && nice -n 15 python src/h1archive.py '+('create' if final else 'snapshot')
    exp=json.loads(bridge.remote(h,cmd,timeout=1800))
    prev=read(O/(h+'.verified.json')) or {}
    size=max(0,exp['size']-prev.get('size',0))
    if shutil.disk_usage(target).free < size+10*1024**3:
        event('space',host=h,required=size)
        raise OSError('keep existing host archive, insufficient local headroom')
    cfg=bridge.config[h]
    import shlex
    args=['rsync','-a','--partial','--timeout=300','-e',shlex.join(cfg[:-1]),cfg[-1]+':h1/archive/',str(target)+'/']
    # Include same-second, same-size pointer changes in every batch.
    for retry in range(2):
        z=sp.run(args+[],timeout=10800,capture_output=True)
        if z.returncode:raise RuntimeError((z.returncode,z.stderr[-180:].decode(errors='replace')))
        try:
            n=verify(target,O/(h+'.hashes.json'),exp,final)
            break
        except (AssertionError, ValueError):
            if retry:raise
            args.insert(1,'--checksum')
    exp.update(host=h,verified=n,at=stamp(),final=final,assessed=read(target/'snapshot.json')['state']['assessed'])
    put(O/(h+'.verified.json'),exp);event('backed_up',**exp)
    print(h,n,exp['size'],exp['assessed'],flush=True)
def loop():
    with (O/'batches.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not (O/'stop-batches').exists():
            for h in HOSTS:
                if (O/'stop-batches').exists():return
                try:
                    v=read(O/(h+'.json'))
                    prev=read(O/(h+'.verified.json'))
                    if not prev or v and v['assessed']>=prev['assessed']+4*65536:fetch(h)
                except Exception as e:event('backup_pending',host=h,detail=str(e)[:220])
            if (O/'confirmed.json').exists():break
            time.sleep(300)
if __name__=='__main__':
    os.umask(0o077)
    job=sys.argv[1]
    if job in ('snapshot','create'):create(job=='create')
    elif job in ('fetch','final','batches'):
        bridge.config=read(O/'connections.json')
        if job=='batches':loop()
        else:
            for h in sys.argv[2:] or HOSTS:fetch(h,job=='final')
    else:raise ValueError(job)
