"""Compare early training-start risk across distinct rejected policies. No candidate ranking."""
from support import *
def controls(q,mode):
    seen={x['policy'] for x in q['jobs'] if x['mode']==mode and x['improved']}
    for r in reversed(q['jobs']):
        if r['mode']!=mode or r['policy'] in seen:continue
        seen.add(r['policy'])
        yield r
def jobs(q):
    mode='bare' if H=='A' else 'passive'
    for r in controls(q,mode):
        job=r['id']
        ref=STAGE/'checkpoints'/H/job/'latest.npz'
        assert sha(ref)==read(SH/job/'gate.json')['weights']==r['policy']
        dest=STAGE/'support'/H/'landing'/job
        for i in range(96):
            if not (dest/f'{i:02}.json').exists():yield i,mode,job,ref,r['policy']
def free_workers(old,used,n,free):
    if free<2400:return 0
    if not 0.<=used<=1.2:return old
    if used<.95:return min(n,old+max(1,math.ceil((1.-used)*n)))
    if used>.99:return max(0,old-1)
    return old
def idle():
    lower_priority()
    if hasattr(os,'SCHED_IDLE'):
        try:os.sched_setscheduler(0,os.SCHED_IDLE,os.sched_param(0))
        except PermissionError:pass
def run():
    preflight();field();lease(600)
    root=STAGE/'manifest'/H
    log=STAGE/'logs'/f'risk-{H}.jsonl'
    width=capacity()['workers'];cap=capacity()['capacity']
    n=0;pending={};todo=[];last=time.monotonic();before=counter();steps=0;last_id=0
    with ProcessPoolExecutor(width,initializer=idle) as pool:
        while True:
            lease(150)
            if (ROOT/'STOP').exists():return
            for f in list(pending):
                if f.done():
                    steps+=f.result()
                    del pending[f]
            q=read(root/'queue.json')
            if q['complete']:return
            if last_id!=q['next_id']:
                todo=list(jobs(q));last_id=q['next_id']
            now=time.monotonic();elapsed=now-last
            if elapsed>=60:
                new=counter();fraction=(new-before)/(elapsed*cap);before=new;last=now
                mem=pressure()
                n=free_workers(n,fraction,width,mem['free_MiB']) if todo else 0
                with log.open('a') as f:
                    f.write(json.dumps(dict(time=time.time(),window=elapsed,utilization=fraction,capacity=cap,
                           diagnostic_sps=steps/elapsed,workers=n,remaining=len(todo),selection=False,**mem))+'\n')
                steps=0
            try:hb=read(ROOT/'ops/cluster.json')
            except FileNotFoundError:hb={}
            if hb.get('both') and 0<=time.time()-hb['at']<180 and hb['remaining']>600 and hb['free_min']>=8:
                while todo and len(pending)<n:
                    key=todo.pop(0)
                    if key in pending.values():continue
                    pending[pool.submit(run_one,key)]=key
            if q['needs_audit'] and not pending and not todo:return
            time.sleep(.2 if pending else 4)
if __name__=='__main__':
    if sys.argv[1:]!=['--run']:raise SystemExit('expected --run')
    with lock(ROOT/'ops/locks/risk'):run()
