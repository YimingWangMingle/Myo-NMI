"""Checksum-addressed H2 work queues. Run one dispatcher per server."""
from h2core import *
from h2plan import tasks,lock,choose
import multiprocessing as mp
import fcntl, traceback, random, shutil, zipfile, io

def event(**kw):
    with (ROOT/'logs/events.jsonl').open('a') as f:
        f.write(js(dict(host=H,epoch=time.time(),**kw))+'\n')
def path(t,cross=False):
    return R/('cross' if cross else 'runs')/t['id']
def cached(t,cross=False,deep=True):
    p=path(t,cross)
    try:
        if (p/'ok').read_text()!=sha(p/'metrics.json'):return False
        r=get(p/'metrics.json')
        return (r['key']==t['key'] and r['protocol']==t['protocol'] and r['id']==t['id'] and
                (not deep or r['trace_sha']==sha(p/'trace.npz')))
    except (FileNotFoundError,ValueError,KeyError):
        return False
def save_npz(p,t):
    tmp=p.with_suffix('.part')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=2) as f:
        for k,v in t.items():
            if k in ('muscle','human'):v=v.astype('<f4')
            if k in ('steps','feet','shield'):v=v.astype('u1')
            fp=io.BytesIO()
            np.save(fp,v,allow_pickle=False)
            f.writestr(k+'.npy',fp.getvalue())
    tmp.replace(p)

def run(args):
    t,cross=args
    active()
    p=path(t,cross)
    p.mkdir(parents=True,exist_ok=True)
    with (p/'lock').open('a') as fd:
        fcntl.flock(fd,fcntl.LOCK_EX)
        if cached(t,cross):return 'cached'
        if (p/'metrics.json').exists():event(action='corrupt_or_partial',id=t['id'])
        for attempt in range(2):
            active()
            try:
                event(action='start',id=t['id'],cross=cross,attempt=attempt)
                r,tr=sim(t,get(R/'wave.json'))
                save_npz(p/'trace.npz',tr)
                r['trace_sha']=sha(p/'trace.npz')
                put(p/'metrics.json',r)
                put(p/'ok',sha(p/'metrics.json'))
                event(action='done',id=t['id'],cross=cross,fall=r['fall'],wall=r['elapsed'])
                return 'done'
            except InterruptedError:raise
            except Exception:
                event(action='exception',id=t['id'],attempt=attempt,trace=traceback.format_exc())
                if attempt:raise
                init()

def queue(ts):
    rng=random.Random(5601)
    data={}
    for t in ts:data.setdefault((t['bin'],t['cap'],t['ctl']),[]).append(t)
    out=[]
    while data:
        keys=list(data)
        rng.shuffle(keys)
        for key in keys:
            out.append(data[key].pop())
            if not data[key]:del data[key]
    return out

def dispatch(ts,group,cross=False):
    pending=[(t,cross) for t in ts if not cached(t,cross)]
    status=dict(group=group,total=len(ts),cached=len(ts)-len(pending),done=0,workers=N)
    def beat():
        put(R/'heartbeat.json',dict(status,epoch=time.time(),host=H))
    beat()
    if pending:
        active()
        with mp.Pool(min(N,len(pending)),initializer=init) as pool:
            stream=pool.imap_unordered(run,pending,chunksize=1)
            while status['done']<len(pending):
                active()
                try:
                    stream.next(20)
                    status['done']+=1
                except mp.TimeoutError:pass
                beat()
    print(js(status),flush=True)
    return status
def refcheck(ts):
    ref=Path(os.environ['H1_REF'])
    assert sha(ref/'human.npz')==FILES['h1_selected.npz']
    candidate=get(ref/'confirmed.json')['candidate']
    assert candidate['added']==7995392 and candidate['host']=='A'
    assert FILES['h1_selected.npz']+'  human.npz' in (ref/'SHA256SUMS').read_text()
    diff=[]
    rr=[]
    for t in ts:
        p=path(t)
        a=ref/('passive-%02d'%t['index'])
        b=get(a/'metrics.json')
        v=get(p/'metrics.json')
        assert sha(a/'trace.npz')==b['trace_sha'] and b['human']==FILES['h1_selected.npz']
        for k in ('source','start_sha','steps','passed','completed','fall','speed','abs_dy','gap','alt','per_m'):
            assert v[k]==b[k],(k,t['id'],v[k],b[k])
        with np.load(a/'trace.npz') as old,np.load(p/'trace.npz') as new:
            for k in ('time','pose','feet','steps','cmd','interval'):
                assert np.array_equal(old[k],new[k]),(k,t['id'])
            err=np.max(abs(old['human_out']-new['human']))
            assert err==0
        rr.append(v)
        diff.append(dict(id=t['id'],source=v['source'],H1_metrics=sha(a/'metrics.json'),trace=v['trace_sha'],
                         action_error=err,trajectory=v['trajectory'],metrics_identical=True))
    assert len(rr)==24 and sum(v['passed'] for v in rr)==22
    assert {v['index'] for v in rr if v['fall'] and v['seconds']<1}=={0,19}
    assert abs(next(v['gap'] for v in rr if v['index']==19)-58.43)<.02
    good=[v for v in rr if v['completed']]
    status=dict(n=24,passed=22,speed=np.mean([v['speed'] for v in good]),med=np.median([v['abs_dy'] for v in good]),
                h1_lock=sha(ref/'confirmed.json'),rows=diff,protocol=rr[0]['protocol'])
    assert abs(status['speed']-.948)<.001 and abs(status['med']-.153)<.001
    put(R/'reproduced.json',status,True)
    print('H1 verified',status['passed'],status['speed'],status['med'],flush=True)

def initial(ts):
    base=[t for t in ts if t['queue']=='base']
    if H=='B':
        cross=[t for t in base if t['index'] in (1,19)]
        dispatch(cross,'cross',True)
        ref=get(Path(os.environ['H1_REF'])/'confirmed.json')
        assert ref['candidate']['added']==7995392
        put(R/'crosscheck.json',[get(path(t,True)/'metrics.json') for t in cross],True)
        group=queue(t for t in ts if t['queue']=='cal')
        dispatch(group,'calibration')
        choose()
    else:
        dispatch(base,'reproduce')
        refcheck(base)
        for q in ('e1','challenge','e2'):dispatch(queue(t for t in ts if t['queue']==q),q)
    put(R/'initial.ok',sha(R/'locked.json'))
def reserve(ts):
    # One owner per shard. A coordinator can atomically lease unclaimed shards to idle workers.
    shards=queue(t for t in ts if t['queue']=='e3')
    return [shards[i:i+16] for i in range(0,len(shards),16)]
def claim(j,owner):
    p=R/'leases'/('%03d'%j)
    p.parent.mkdir(exist_ok=True)
    try:
        with p.open('x') as f:f.write(owner)
        return True
    except FileExistsError:
        return p.read_text()==owner

def extra(ts):
    assert (R/'initial.ok').read_text()==sha(R/'locked.json')
    shards=reserve(ts)
    def work():
        # Local first; leases cannot change after first claim.
        local=[j for j in range(len(shards)) if ('A' if j%2==0 else 'B')==H]
        for j in local:
            if claim(j,H):yield j
        for j in range(len(shards)):
            p=R/'leases'/('%03d'%j)
            if j not in local and p.exists() and p.read_text()==H:yield j
    for j in work():
        dispatch(shards[j],'extra-%03d'%j)
        put(R/'leases'/('%03d.ok'%j),H)
    put(R/'idle',str(time.time()))

def verify(ts):
    wanted=[]
    shards=reserve(ts)
    for j,shard in enumerate(shards):
        p=R/'leases'/('%03d'%j)
        if p.is_file() and p.read_text()==H:wanted.extend(shard)
    wanted+=[t for t in ts if t['queue']!='e3' and (t['queue']=='cal')==(H=='B')]
    assert all(cached(t) for t in wanted)
    assert {p.parent.name for p in (R/'runs').glob('*/ok')}=={t['id'] for t in wanted}
    rows=[get(path(t)/'metrics.json') for t in wanted]
    check('after')
    put(R/('records-'+H+'.json'),rows)
    print('verified',H,len(rows),sha(R/('records-'+H+'.json')),flush=True)
def main():
    active()
    mode=sys.argv[1]
    if mode=='status':
        print((R/'heartbeat.json').read_text().strip() if (R/'heartbeat.json').exists() else 'waiting')
        return
    ts=tasks()
    if mode=='lease':
        assert sys.argv[2]!=H
        for j in reversed(range(len(reserve(ts)))):
            if ('A' if j%2==0 else 'B')!=H:continue
            p=R/'leases'/('%03d'%j)
            if not p.exists() and claim(j,sys.argv[2]):print(j);return
        print(-1)
        return
    if mode=='receive':
        assert claim(int(sys.argv[2]),H)
        return
    with (R/'pool.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if mode in ('start','resume'):
            initial(ts)
            extra(ts)
        elif mode=='extra':extra(ts)
        elif mode=='verify':verify(ts)
        else:raise ValueError(mode)
if __name__=='__main__':main()

