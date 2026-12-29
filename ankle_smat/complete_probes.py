"""Use idle training CPUs to finish historical winners' partially sampled diagnostic cohorts."""
from support import *
def unfinished(q,role,root,listing):
    mode='bare' if role=='A' else 'passive'
    modes=[mode,'mass','passive'] if role=='A' else [mode,'bare']
    best=q.get('best',{}).get(mode,{}).get('id')
    used=set()
    for record in reversed(q['jobs']):
        name=record['id']
        if record['mode']!=mode or not record.get('improved') or name==best:continue
        if record['policy'] in used:continue
        used.add(record['policy'])
        # Continue only a cohort where the regular idle jobs already sampled a subset.
        if not any((root/k).exists() for k in (name,name+'-cross-mass',name+'-cross-passive',name+'-cross-bare')):continue
        if not listing(name,record['policy']):continue
        for i in range(96):
            for condition in modes:
                label=name if condition==mode else name+'-cross-'+condition
                if not (root/label/f'{i:02}.json').exists():
                    yield (i,condition,label,name,record['policy'])
def work(q):
    root=STAGE/'support'/H/'landing'
    def check(name,digest):
        folder=STAGE/'checkpoints'/H/name
        return sha(folder/'latest.npz')==digest==read(SH/name/'gate.json')['weights']
    for i,mode,label,name,token in unfinished(q,H,root,check):
        yield (i,mode,label,STAGE/'checkpoints'/H/name/'latest.npz',token)
def recent(name):
    path=STAGE/'logs'/f'{name}-{H}.jsonl'
    if not path.is_file():return {}
    lines=path.read_text().splitlines()
    return next((json.loads(s) for s in reversed(lines) if s.endswith('}')),{})
def allowance(main,side,active,width,old,now):
    if not main or now-main['time']>140 or main['free_MiB']<2300:return 0
    if main['remaining'] or side.get('available',0)>0 or active.get('secondary_pending',0)>0:return 0
    use=main['utilization']
    if use<0. or use>1.1:return 0
    if use>=.985:return max(0,old-1)
    if use<.95:return min(width,max(1,old+math.ceil(width*(1.-use))))
    return old
def run():
    lease(600);preflight();field()
    limit=capacity()['workers'];n=0;last=0;pending={};count=0;todo=[]
    log=STAGE/'logs'/f'history-fill-{H}.jsonl'
    with ProcessPoolExecutor(limit,initializer=lower_priority) as pool:
        while True:
            lease(180);now=time.time()
            for future in list(pending):
                if future.done():
                    count+=future.result()
                    del pending[future]
            if now-last>5:
                r=recent('landing')
                if r and r['time']>last:
                    q=read(STAGE/'manifest'/H/'queue.json')
                    if q['complete']:return
                    n=allowance(r,recent('crossover'),recent('combined'),limit,n,now)
                    if q['needs_audit']:n=0
                    todo=list(work(q)) if n else []
                    if not todo:n=0
                    last=r['time']
                    note=dict(time=now,source_time=last,fraction=r['utilization'],available=len(todo),
                          lower_priority=n,integrated=count,kind='unranked historical training-bank diagnostics')
                    with log.open('a') as f:f.write(json.dumps(note)+'\n')
            p=ROOT/'ops/cluster.json'
            if n and todo and now-last<130 and p.is_file():
                try:joint=read(p)
                except FileNotFoundError:joint=None
                if joint and joint['both'] and 0<=now-joint['at']<180 and joint['remaining']>=600 and joint['free_min']>=8:
                    while todo and len(pending)<n:
                        task=todo.pop(0)
                        if task in pending.values():continue
                        pending[pool.submit(run_one,task)]=task
            time.sleep(.5 if pending else 4)
if __name__=='__main__':
    with lock(ROOT/'ops/locks/history-fill'):run()
