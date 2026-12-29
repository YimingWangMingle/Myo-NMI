"""Low-priority training-bank crossover. No optimization, selection or holdout access."""
import support as aux
from support import *
def schedule():
    # For an unassisted reference, distinguish payload from passive elasticity.
    # For the direct arm isolate the effect of removing the device.
    primary='bare' if H=='A' else 'passive'
    modes=['mass','passive'] if H=='A' else ['bare']
    path=STAGE/'manifest'/H/'queue.json'
    if not path.exists():return
    q=read(path)
    if q['needs_audit'] or q['complete'] or primary not in q['best']:return
    key=q['best'][primary]['id']
    policy=STAGE/'checkpoints'/H/key/'latest.npz'
    digest=sha(policy)
    assert digest==read(SH/key/'gate.json')['weights']
    # Keep the crossover labels in their own directories. The ordinary landing
    # observer only writes h1 and the unadorned experiment name.
    for i in range(96):
        for mode in modes:
            study=key+'-cross-'+mode
            if not (STAGE/'support'/H/'landing'/study/f'{i:02}.json').exists():
                yield (i,mode,study,policy,digest)
    if H=='A':
        cp=SEED/'h1_selected.npz';digest=sha(cp)
        for i in range(96):
            if not (STAGE/'support'/H/'landing/h1-cross-mass'/f'{i:02}.json').exists():
                yield (i,'mass','h1-cross-mass',cp,digest)
def run():
    preflight();field();lease(600)
    cap=capacity()['capacity'];maxw=capacity()['workers']
    source=STAGE/'logs'/('landing-'+H+'.jsonl')
    log=STAGE/'logs'/('crossover-'+H+'.jsonl')
    active={};work=[];limit=0;last=0;done=0
    with ProcessPoolExecutor(maxw,initializer=lower_priority) as pool:
        while True:
            lease(180)
            for task in list(active):
                if task.done():
                    done+=task.result()
                    del active[task]
            lastrow=json.loads(source.read_text().strip().splitlines()[-1])
            if lastrow['time']>last:
                last=lastrow['time'];use=lastrow['utilization']
                q=STAGE/'manifest'/H/'queue.json'
                if q.exists() and (read(q)['complete'] or read(q)['needs_audit']):break
                work=list(schedule())
                if lastrow['remaining'] or not work or lastrow['free_MiB']<2200:limit=0
                elif use<.95:limit=min(maxw,max(1,limit+math.ceil((1.-max(0.,use))*cap)))
                elif use>.98:limit=max(0,limit-1)
                stats=dict(time=last,project_fraction=use,workers=limit,available=len(work),complete_steps=done,
                           registration='training-bank only, no policy update or ranking')
                with log.open('a') as f:f.write(json.dumps(stats)+'\n')
            joint=read(ROOT/'ops/cluster.json')
            if (time.time()-last<130 and joint['both'] and 0<=time.time()-joint['at']<180
                  and joint['remaining']>=600 and joint['free_min']>=8):
                while work and len(active)<limit:
                    task=work.pop(0)
                    if task in active.values():continue
                    active[pool.submit(aux.run_one,task)]=task
            time.sleep(.5 if active else 5)
if __name__=='__main__':
    with lock(ROOT/'ops/locks/crossover'):run()
