from relay import *
P=json.loads(F('protocol.yaml').read_text())
def read(f):return json.loads(F(f).read_text())
def put(f,data):
    f=F(f);f.parent.mkdir(exist_ok=True,parents=True)
    t=f.with_suffix('.part');t.write_text(json.dumps(data,indent=2));t.replace(f)
def sha(f):
    with open(f,'rb') as src:return hashlib.file_digest(src,'sha256').hexdigest()
def root(h):return F('servers')/h/remote
ph=sha('protocol.yaml')
def boot(h):
    return sh(h,"test ! -e STOPPED_AFTER_A0R; if ! tmux has-session -t a0r_084649 2>/dev/null;then tmux new-session -d -s a0r_084649 -c \"$PWD\" \"umask 077; export H=$H PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=1; exec $HOME/p0cpu/venv/bin/python -B src/run.py --resume --stop-after A0-R >> logs/run.log 2>&1\"; fi; echo $H")
def start():
    live()
    both(lambda h:copy(h,['logs'],True))
    approved={}
    for h in 'AB':
        d=root(h)/'logs'
        j=read(d/'ready.json')
        assert j['lock']==sha('lock.json') and j['role']==h and read(d/(h+'-checkpoint.json'))['matched']
        for v in ['11','14']:
            a=read(d/(h+'-'+v+'-pre.json'))
            assert a['adapt']['vendor']=={'11':7,'14':18}[v] and 'OK' in (d/(h+'-'+v+'-adapter.log')).read_text()
            for k,x in read('inputs/versions.json')[v].items():
                assert a['modules'][k]['sha']==x
            if v in approved:assert all(a[k]==approved[v][k] for k in ['frozen','adapt','bare','loaded','cfg','mount']),v
            approved[v]=a
    assert approved['11']['bare']==approved['14']['bare'] and approved['11']['frozen']==approved['14']['frozen']
    put('work/approved.json',dict(lock=sha('lock.json'),both_cross_checked=True))
    both(lambda h:copy(h,['work/approved.json']))
    print('cross checked',both(boot))
def status(h):
    s=sh(h,"cat logs/status.json; test ! -s logs/finished.json || echo finished")
    a=json.loads(s.split('finished')[0])
    a['finished']=s.endswith('finished\n')
    return a
def supervise():
    sent=set()
    if F('work').is_dir():sent=set(int(t.stem.split('-')[-1]) for t in F('work').glob('handoff-*.json'))
    while time.time()+3600<stop and not F('STOPPED_AFTER_A0R').exists():
        try:
            a=both(status);put('logs/cluster.json',a)
            s=[(h,r['done'],r['closed'],r['pending'],r['failed'],r['phase']) for h,r in a.items()]
            print(time.time(),s,flush=True)
            if all(r['finished'] for r in a.values()):break
            if any(time.time()-r['time']>140 and not r['finished'] for r in a.values()):print('stale',flush=True)
            donor='B' if a['B']['pending']>=a['A']['pending'] else 'A'
            rec='A' if donor=='B' else 'B'
            f=a[rec];d=a[donor];blocks=[i for i in d['blocks'] if i not in sent]
            if blocks and not f['finished'] and f['done']>=50 and d['pending']>=20 and (d['pending']>=f['pending']*1.65+12 or (f['closed']>=12 and d['pending']>f['pending']+15 and f['closed']>=1.3*d['closed'])):
                i=blocks[-1];path=f'work/handoff-{i:02}.json'
                put(path,{'index':i,'protocol':ph,'from':donor})
                copy(donor,[path]);time.sleep(1.5)
                ack=json.loads(sh(donor,'cat logs/handoff/'+F(path).name))
                assert ack['ack'] and ack['index']==i
                put(path,ack);copy(rec,[path]);sent.add(i)
                print('group reassigned',i,donor,rec,flush=True)
        except Exception as e:print('retry',str(e)[-240:],flush=True)
        time.sleep(20)
def fetch(h):
    dst=root(h)/'out'/ph
    verified={}
    while time.time()+200<stop:
        try:
            copy(h,['logs'],True)
            done=(root(h)/'logs/finished.json').exists()
            t=time.time();copy(h,['out'],True)
            for p in sorted(dst.glob('*.json')):
                if p.stem in verified:continue
                j=read(p);f=p.with_suffix('.npz')
                if not f.exists():continue
                assert j['lock']==sha('lock.json') and j['protocol']==ph and j['role']==h
                assert sha(f)==j['archive'] and f.stat().st_size==j['size'],str(f)
                verified[p.stem]=dict(bytes=j['size'],data=j['archive'],record=sha(p))
            put(f'logs/verified-{h}.json',verified)
            print(h,len(verified),sum(x['bytes'] for x in verified.values())//10**6,'MB','in',round(time.time()-t,1),flush=True)
            if done and len(verified)==len(read(root(h)/'logs/finished.json')['done']):break
        except Exception as e:print('fetch retry',str(e)[-250:],flush=True)
        time.sleep(30)
if __name__=='__main__':
    if sys.argv[1]=='start':start()
    elif sys.argv[1]=='watch':supervise()
    elif sys.argv[1]=='fetch':both(fetch)
    elif sys.argv[1]=='go':
        start()
        with concurrent.futures.ThreadPoolExecutor(3) as pool:
            futures=[pool.submit(supervise),pool.submit(fetch,'A'),pool.submit(fetch,'B')]
            for f in futures:f.result()
