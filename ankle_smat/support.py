"""Use idle capacity for a bounded, unranked diagnostic of landing and ankle onset."""
from fill import *
def run_one(task):
    index,mode,name,cp,code=task
    lease(120)
    assert sha(cp)==code
    path=STAGE/'support'/H/'landing'/name/f'{index:02}.json'
    if path.exists():
        row=read(path);assert row['weights']==code
        return row['ticks']
    b=bank('train')
    r,_,v,z=simulate(mode,index,seconds=8,starts=b,policy=actor_weights(cp),speed_input=.9)
    bw=r['mass_kg']*9.81
    load=v['vgrf_N']/bw
    feet=v['obs'][:,60:64].reshape(-1,2,2).sum(axis=1)
    peak=np.max(load,axis=0)
    over=np.any((z[:,:,:2]>.349+1e-8)|(z[:,:,:2]< -1.134-1e-8),axis=(1,2))
    t=np.flatnonzero(over)
    parts=[]
    for j in range(2):
        hit=np.flatnonzero(v['hit'][:,j])
        for k in hit:
            a=max(0,k-3);end=min(k+3,len(load))
            parts.append([j,int(k),float(np.max(load[a:end,j])),float(v['qpos'][k,12+j*17]),float(v['qvel'][k,12+j*17])])
    r.update(weights=code,train_only=True,selection=False,version=P['version'],starts=sha(SEED/'train.npz'),
        onset_SI=parts,peak_BW=peak,sensor_rmse_BW=np.sqrt(np.mean((load-feet)**2,axis=0)),
        first_over_s=None if not len(t) else float(t[0]*DT),initial_over=bool(np.any((z[0,:,0]>.349+1e-8)|(z[0,:,0]<-1.134-1e-8))),
        first_100ms_over=bool(over[:120].any()))
    put(path,r)
    return r['ticks']
def tasks():
    mode='passive' if H=='B' else 'bare'
    src=[('h1',SEED/'h1_selected.npz')]
    q=STAGE/'manifest'/H/'queue.json'
    if q.is_file():
        record=read(q)
        if mode in record['best']:
            name=record['best'][mode]['id']
            src.insert(0,(name,STAGE/'checkpoints'/H/name/'latest.npz'))
    for job,cp in src:
        digest=sha(cp)
        for i in range(96):
            if not (STAGE/'support'/H/'landing'/job/f'{i:02}.json').exists():
                yield (i,mode,job,cp,digest)
def counter():
    # Include all live project children, also the renderer which may be outside tmux.
    ours={}
    for e in Path('/proc').iterdir():
        if not e.name.isdigit():continue
        try:
            if (e/'cwd').readlink().resolve()!=ROOT:continue
            s=(e/'stat').read_text().rsplit(')',1)[1].split()
            ours[int(e.name)]=(int(s[1]),sum(int(s[i]) for i in (11,12,13,14)))
        except (OSError,IndexError,ProcessLookupError):continue
    return sum(t for parent,t in ours.values())/os.sysconf('SC_CLK_TCK')
def main():
    preflight();field();lease(600)
    last=time.monotonic();a=counter();cap=capacity()['capacity'];width=capacity()['workers']
    log=STAGE/'logs'/('landing-'+H+'.jsonl')
    pending={};count=0;limit=0;queue=[];before=0
    with ProcessPoolExecutor(width,initializer=lower_priority) as pool:
        while True:
            lease(150)
            for f in list(pending):
                if f.done():
                    count+=f.result()
                    del pending[f]
            now=time.monotonic();delta=now-last
            if delta>=60:
                b=counter();rate=(b-a)/(delta*cap)
                stats=pressure()
                qfile=STAGE/'manifest'/H/'queue.json'
                if qfile.exists():
                    q=read(qfile)
                    if q['needs_audit'] or q['complete']:break
                queue=list(tasks())
                if rate<.95 and stats['free_MiB']>2200 and queue:
                    limit=min(width,max(1,limit+math.ceil((1.-max(rate,0))*cap)))
                elif stats['free_MiB']<2200 or rate>.98:limit=0
                with log.open('a') as f:f.write(json.dumps(dict(time=time.time(),window=delta,utilization=rate,
                     capacity=cap,diagnostic_sps=(count-before)/delta,workers=limit,remaining=len(queue),**stats))+'\n')
                last=now;a=b;before=count
            hb=read(ROOT/'ops/cluster.json')
            if hb['both'] and 0<=time.time()-hb['at']<180 and hb['remaining']>=600 and hb['free_min']>=8:
                while queue and len(pending)<limit:
                    task=queue.pop(0)
                    if task in pending.values():continue
                    pending[pool.submit(run_one,task)]=task
            time.sleep(1 if pending else 5)
if __name__=='__main__':
    with lock(ROOT/'ops/locks/landing'):main()
