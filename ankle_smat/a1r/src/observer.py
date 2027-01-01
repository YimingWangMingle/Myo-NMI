"""Fill otherwise idle core time with matched, train-only recovery and stride audits."""
from host_gate import require_worker
require_worker()
from stride_run import verify
from stride_search import *
from idle import background
from local import running
import collections
def reading(pg):
    hz=os.sysconf('SC_CLK_TCK');s=os.sysconf('SC_PAGE_SIZE');cpu=0;mem=0
    for p in Path('/proc').glob('[0-9]*/stat'):
        try:
            aa=p.read_text().rsplit(')',1)[1].split()
            if int(aa[2])!=pg:continue
            cpu+=sum(int(aa[k]) for k in (11,12,13,14))
            mem+=int(aa[21])
        except (OSError,ValueError,IndexError):continue
    return cpu/hz,s*mem/2**20
def dispatch():
    assert H=='A'
    v=verify()
    put(Q/'observer.json',dict(issuer='A',allowed='train',via=sha(Q/'stride.json'),code=sha('src/observer.py'),expires=v['expires']))
def allowed():
    check()
    if (OUT/'approved-bare.json').exists() or (Q/'after-bare.json').exists() or (Q/'handoff.json').exists():return False
    return running('supervisor') and running('stride')
def taskid():
    active=read(ROOT/'state.json')
    c=active.get('candidate') or ''
    if not c:return '',0,'none'
    path=OUT/'candidates'/c
    for trial,t,part in [(LOG/'stride.json','ticks','search'),(LOG/'training.json','steps','ppo')]:
        if not trial.exists():continue
        x=read(trial)
        if part=='search' and x['name']==c and not (path/'search/summary.json').exists():return c,x[t],part
        if part=='ppo' and x['candidate']==c and not (path/'trained.json').exists():return c,x[t],part
    return c,0,'screen or full evaluation'
def audit(job):
    fold,digest,i,path=job
    assert os.sched_getscheduler(0)==os.SCHED_IDLE
    check()
    assert sha(path)==digest and i in read(Q/'first.json')['legal']
    r=sweep((i,500,weights(path),False))
    assert r['hash']==arr(bank('train')['state'][i])
    put(fold/f'{i:02}.json',dict(**r,policy=digest,training=False,objective='paired training-bank diagnosis'))
    return r['nsub']
def backlog(v):
    p=OUT/'train_checks';p.mkdir(exist_ok=True)
    rows=[read(t) for t in (OUT/'registry').glob('*.json')]
    accepts={r['candidate']:r for r in rows if r['cid']==2}
    d=read(OUT/'leaders.json');order=[d['balanced'],d['humanlike']]+[r['candidate'] for r in sorted(accepts.values(),key=lambda a:a['time'],reverse=True)]
    seen=set()
    for key in order:
        if key not in accepts:continue
        digest=accepts[key]['sha']
        if digest in seen:continue
        seen.add(digest)
        fold=p/digest
        if (fold/'summary.json').exists():continue
        fold.mkdir(exist_ok=True)
        todo=[i for i in v['hard']+v['normal'] if not (fold/f'{i:02}.json').exists()]
        if todo:return collections.deque((fold,digest,i,OUT/'candidates'/key/'latest.npz') for i in todo)
        r=[read(fold/f'{i:02}.json') for i in v['legal']]
        assert all(a['policy']==digest and a['split']=='train' for a in r)
        failures=[a['i'] for a in r if not a['ok']]
        candidates=[a['err'] for a in r if a['ok']]
        put(fold/'summary.json',dict(name=key,policy=digest,split='train',size=len(r),failed=failures,failed_to_complete=sum(a['steps']!=500 for a in r),
            recovered=sum(a['ok'] and a['i'] in v['hard'] for a in r),physical=sum(a['nsub'] for a in r),median=np.median(candidates,axis=0) if candidates else None))
    return collections.deque()
def monitor():
    v=verify();z=read(Q/'observer.json')
    assert z['issuer']=='A' and z['via']==sha(Q/'stride.json') and z['code']==sha('src/observer.py') and z['expires']==v['expires']
    while running('idle') or not (OUT/'R1_rolling/summary.json').exists() and H=='A' or not running('supervisor'):
        check()
        if not running('stride'):return
        time.sleep(12)
    if not allowed():return
    service=read(WORK/'service.json')['pid']
    proc=os.getpgid(service);mine=os.getpgrp()
    assert proc!=mine and Path(f'/proc/{service}/cwd').resolve()==ROOT
    t=time.monotonic();m=capacity();size=m['workers']
    prev=reading(proc)[0];extra=reading(mine)[0]
    now=taskid();n=0;io=pressure();tasks=collections.deque();busy=set();next_scan=0.;prior=[]
    pct=[json.loads(x)['utilization'] for x in (LOG/'service-cpu.jsonl').read_text().splitlines()[-2:]]
    slots=0 if len(pct)<2 or max(pct)>=.95 else min(size,math.ceil(size*(1.-np.mean(pct)))+1)
    with concurrent.futures.ProcessPoolExecutor(size,mp_context=multiprocessing.get_context('fork'),initializer=background) as pool:
        while allowed():
            if not Path(f'/proc/{service}/stat').exists():break
            t2=time.monotonic();dt=t2-t;load0=pressure()
            done={k for k in busy if k.done()};busy-=done
            for job in done:n+=job.result()
            if dt>=60:
                fore,rss=reading(proc);bg,rss2=reading(mine)
                main=(fore-prev)/(dt*m['capacity']);both=(fore-prev+bg-extra)/(dt*m['capacity'])
                prog=taskid()
                rate=(prog[1]-now[1])/dt if now[0]==prog[0] and now[2]==prog[2] and prog[1]>now[1] else None
                pct.append(both);decision='hold'
                if load0['free_MiB']<2800 or load0['swap_MiB']>io['swap_MiB']+8:
                    slots=0;decision='memory'
                elif rate and len(prior)>1 and prior[-1][0]==prog[2] and rate<.9*prior[-1][1]:
                    slots=max(0,slots-1);decision='protect active sampler throughput'
                elif len(pct)>=2 and max(pct[-2:])<.95:
                    slots=min(size,slots+1);decision='add train-only audit'
                elif min(pct[-2:])>.985 and slots>=3 and main>.92:
                    slots-=1;decision='reduce queue'
                if rate:prior.append((prog[2],rate))
                sample=dict(host=H,elapsed=dt,at=time.time(),foreground=main,project=both,cores=m['capacity'],candidate=prog[0],
                    job=prog[2],effective_steps_s=rate,diagnostic_substeps=n,slots=slots,outstanding=len(busy),queued=len(tasks),decision=decision,
                    memory_MiB=rss+rss2,**load0)
                write_log(LOG/'overall.jsonl',sample);put(LOG/'observer.json',sample)
                t=t2;prev=fore;extra=bg;n=0;io=load0;now=prog
            if not tasks and not busy and t2>=next_scan:
                tasks=backlog(v);next_scan=t2+12
            while tasks and len(busy)<slots and load0['free_MiB']>2800:
                busy.add(pool.submit(audit,tasks.popleft()))
            if busy:concurrent.futures.wait(busy,timeout=2.,return_when=concurrent.futures.FIRST_COMPLETED)
            else:time.sleep(3)
if __name__=='__main__':
    if sys.argv[1:]==['issue']:dispatch()
    elif not sys.argv[1:]:
        with lock(WORK/'observer.lock'):monitor()
    else:raise SystemExit(2)
