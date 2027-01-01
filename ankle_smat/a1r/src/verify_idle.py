"""Use measured spare CPU time for independent, low-priority training-bank verification."""
from host_gate import require_worker
require_worker()
from extended_observer import *
def assign(size,slots,mem,swap,rate,base,pct,main,phase):
    if mem<2800 or swap>8:return 0,'memory'
    if rate and base and rate<.9*base:return max(0,slots-1),'protect active sampling'
    target=min(size,4 if phase=='search' else 7)
    if len(pct)>=2 and max(pct[-2:])<.95:
        return min(size,max(target,slots+1)),'add training verification'
    if phase!='search' and pct[-1]<.97 and slots<target:return min(target,slots+2),'fill serial update'
    if phase=='search' and len(pct)>=2 and min(pct[-2:])>.985 and slots>3 and main>.92:
        return slots-1,'protect active search'
    return slots,'hold'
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
    slots=min(size,4 if now[2]=='search' else 7) if io['free_MiB']>=2800 else 0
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
                baseline=prior[-1][1] if prior and prior[-1][0]==prog[2] else None
                slots,decision=assign(size,slots,load0['free_MiB'],load0['swap_MiB']-io['swap_MiB'],rate,baseline,pct,main,prog[2])
                if rate:prior.append((prog[2],rate))
                sample=dict(host=H,elapsed=dt,at=time.time(),foreground=main,project=both,cores=m['capacity'],candidate=prog[0],
                    job=prog[2],effective_steps_s=rate,diagnostic_substeps=n,slots=slots,outstanding=len(busy),queued=len(tasks),decision=decision,
                    memory_MiB=rss+rss2,**load0)
                write_log(LOG/'overall.jsonl',sample);put(LOG/'observer.json',sample)
                t=t2;prev=fore;extra=bg;n=0;io=load0;now=prog
            if not tasks and not busy and t2>=next_scan:
                tasks=longer(v);next_scan=t2+4
            while tasks and len(busy)<slots and load0['free_MiB']>2800:
                busy.add(pool.submit(do_audit,tasks.popleft()))
            if busy:concurrent.futures.wait(busy,timeout=2.,return_when=concurrent.futures.FIRST_COMPLETED)
            else:time.sleep(3)

if __name__=='__main__':
    from guarded_run import permit_guarded
    permit_guarded()
    configure_extra()
    with lock(WORK/'observer.lock'):monitor()
