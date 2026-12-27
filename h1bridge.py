"""H1 private relay. Uses existing SSH sessions only. No policy or training data enter source control."""
from pathlib import Path
import hashlib, json, sys, subprocess as sp, shlex, os, time, re, fcntl, shutil
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

O=Path('ops')
R=Path('results')
HOSTS=('A','B')

def stamp():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')
def read(f):
    return json.loads(f.read_bytes()) if f.is_file() else None
def put(f,d):
    f.parent.mkdir(exist_ok=True,parents=True)
    t=f.with_name(f.name+'.part')
    t.write_text(json.dumps(d,allow_nan=False,sort_keys=True)+'\n')
    t.replace(f)
def digest(f):
    with f.open('rb') as s:
        h=hashlib.sha256()
        for chunk in iter(lambda:s.read(1<<20),b''): h.update(chunk)
    return h.hexdigest()
def event(name,**data):
    with (O/'bridge.jsonl').open('a') as f:f.write(json.dumps(dict(time=stamp(),event=name,**data))+'\n')
def qualified(s):
    return s['n']==24 and s['passed']>=22 and s['bad']==0
def pick(cand):
    def rank(v):
        s=v['score']
        return (s['passed'],s['completed'],-s['med'],-s['p90'],-s['error'],v['host']=='A')
    return max((v for v in cand if v and qualified(v['score'])),key=rank,default=None)
def agreement(c,v):
    return bool(v and v['confirmed'] and v['agreement'] and v['host']!=c['host'] and
            v['sha']==c['sha'] and v['inputs']==c['inputs'] and qualified(v['score']) and qualified(c['score']))
def local(op):
    name=Path('host').read_text().strip()
    if op=='read':
        s=read(R/'status.json')
        if not s:raise ValueError('missing status')
        for k in ('candidate','verdict','confirmed','review'):
            d=read(R/(k+'.json'))
            if d:s[k+'_meta']=d if k!='review' else d['node']
        s['hold']=(R/'controls/HOLD').exists()
        s['inbox']=(read(R/'inbox/request.json') or {}).get('sha')
        s['live']=sp.run(['tmux','has-session','-t','=myo-h1-'+name],stderr=sp.DEVNULL).returncode==0
        s['free']=shutil.disk_usage(R).free
        assert s['host']==name
        print(json.dumps(s))
    elif op=='peer':
        d=json.load(sys.stdin)
        assert d['host']!=name and d['inputs']==read(R/'status.json')['inputs']
        put(R/'peer.json',d)
        if name=='A':
            own=read(R/'status.json')
            slim=lambda s:{k:s[k] for k in ('at','added','assessed','best','stage','current','sps','host')}
            a,b=slim(own),slim(d)
            v=dict(A=a,B=b,added=a['added']+b['added'],time=stamp())
            put(R/'combined.json',v)
            put(R/'combined'/('%012d-%012d.json'%(a['assessed'],b['assessed'])),v)
    elif op=='receive':
        req=json.load(sys.stdin)
        assert req['host']!=name and req['inputs']==read(R/'status.json')['inputs']
        assert qualified(req['score']) and digest(R/'inbox/human.npz')==req['sha']
        assert all(r['human']==req['sha'] for r in read(R/'inbox/summary.json'))
        put(R/'inbox/request.json',req)
    elif op=='confirm':
        d=json.load(sys.stdin)
        c=d['candidate'];v=d['verdict']
        assert agreement(c,v) and c['inputs']==read(R/'status.json')['inputs']
        if name==c['host']:assert c==read(R/'candidate.json')
        else:assert v==read(R/'verdict.json')
        put(R/'confirmed.json',d)
        (R/'controls/STOP').touch()
    else:raise ValueError(op)

def remote(h,cmd,data=None,timeout=90):
    arg=config[h]+['cd ~/h1 && umask 077 && '+cmd]
    buf=json.dumps(data).encode() if data is not None else b''
    p=sp.run(arg,input=buf,timeout=timeout,capture_output=True)
    if p.returncode:raise RuntimeError((h,p.returncode,p.stderr[-250:].decode(errors='replace')))
    return p.stdout
def send(h,op,data=None,more=''):
    return remote(h,'python3 src/h1bridge.py '+op+more,data)
def sync_files(h,dest,files,upload=False):
    endpoint=config[h][-1]+':h1/'
    dst=Path(dest)
    dst.mkdir(exist_ok=True,parents=True)
    args=['rsync','-a','--partial','--timeout=180','-e',shlex.join(config[h][:-1])]
    if upload:args+=[str(dst/f) for f in files]+[endpoint+'results/inbox/']
    else:args+=[endpoint+f for f in files]+[str(dst)+'/']
    z=sp.run(args,timeout=600,capture_output=True)
    if z.returncode:raise RuntimeError((h,'sync',z.returncode,z.stderr[-200:].decode(errors='replace')))
def transfer(c,peer):
    origin=c['host'];folder=c['folder']
    assert re.fullmatch(r'rounds/[0-9]{12}',folder)
    target=O/'frozen'/c['sha']
    files=['human.npz','summary.json']
    sync_files(origin,target,['results/'+folder+'/'+t for t in files])
    assert digest(target/'human.npz')==c['sha']
    put(target/'request.json',c)
    remote(peer,'mkdir -p results/inbox')
    sync_files(peer,target,files,True)
    send(peer,'receive',c,' && bash src/h1.sh verify')
    event('verify',host=peer,sha=c['sha'])
def poll(h):
    try:
        s=json.loads(send(h,'read'))
        put(O/(h+'.json'),s)
        if not s['live'] and not s['hold'] and s['stage'] not in ('paused','stopped','waiting','confirmed','discrepancy'):
            remote(h,'bash src/h1.sh wake')
        return s
    except Exception as e:
        event('unavailable',host=h,detail=str(e)[:260])
        return None
def cycle():
    with ThreadPoolExecutor(2) as pool:states=dict(zip(HOSTS,pool.map(poll,HOSTS)))
    status={h:([v['stage'],v['added'],v['current']['passed'],v['best']['score']['passed']] if v else None) for h,v in states.items()}
    put(O/'relay.json',dict(time=stamp(),hosts=status))
    if not all(states.values()):return False
    assert states['A']['inputs']==states['B']['inputs']
    # A receives the B ledger even when the first launch of this relay was delayed.
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(lambda h:send(h,'peer',states['B' if h=='A' else 'A']),HOSTS))
    c=read(O/'selected.json') or pick([s.get('candidate_meta') for s in states.values()])
    if not c:return False
    put(O/'selected.json',c)
    other='B' if c['host']=='A' else 'A'
    s=states[other];v=s.get('verdict_meta')
    if v:
        if not agreement(c,v):
            put(O/'discrepancy.json',dict(candidate=c,verdict=v))
            return False
        d=dict(candidate=c,verdict=v)
        for h in HOSTS:
            send(h,'confirm',d,' && bash src/h1.sh disarm')
        put(O/'confirmed.json',d)
        event('confirmed',sha=c['sha'])
        return True
    if s['inbox']!=c['sha']:transfer(c,other)
    elif not s['live'] and not s['hold'] and s['stage'] not in ('paused','stopped'):
        remote(other,'bash src/h1.sh verify')
    return False

if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1] in ('relay','once'):
        config=read(O/'connections.json')
        lock=(O/'relay.lock').open('a')
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        event('started')
        while not (O/'pause-relay').exists():
            try:
                if cycle():break
            except Exception as e:event('retry',detail=str(e)[:300])
            if sys.argv[1]=='once':break
            time.sleep(75)
    else:local(sys.argv[1])
