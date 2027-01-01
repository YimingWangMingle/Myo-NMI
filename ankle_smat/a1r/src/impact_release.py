"""Reproduce a native-rate perturbation from the original training state. Check the unmodified policy for ten more seconds."""
from host_gate import require_worker
require_worker()
from native_control import *
def verify_release(job):
    tag,d,w,c,folder=job
    assert d['admitted'] and d['split']=='train' and d['legal']==arr(bank('train')['state'][d['i']])
    assert d['i'] in read('queue/stride.json')['normal']
    w=align(w);e=sim();net=load()[1].actor;m,x=e.m,e.d
    dz=wave(c)
    if d['side']:dz=dz.reshape(-1,2,13)[:,::-1].reshape(-1,26)
    stop=BEFORE+19
    assert len(dz)==STEPS and not dz[stop:].any()
    legs=foot_ids(m)
    captures=[]
    for idx in range(2):
        restore(e,d['i'])
        assert e.suit is None and e.bank is bank('train')
        buffer=[];gap=clear(x.qpos);first=None;handed=None
        for j in range(d['tick']+stop+500):
            offset=j-d['tick']
            if offset==0:
                np.testing.assert_array_equal(snap(e)[0],d['snapshot'][0])
            if offset==stop:handed=x.time
            ob=obs(e);a=net(w,ob)
            u=np.clip(a+dz[offset],-1.,1.) if 0<=offset<stop else a
            if offset>=-10:
                buffer.append(np.r_[x.time,vertical(m,x,legs),x.qpos[[0,1,2,11,28,12,29]],ob,u,a])
            checked_step(e,u);gap=min(gap,e.min_gap)
            if e.fell or gap< -1.e-8:
                first=dict(tick=e.tick,substep=round(x.time/DT),fall=e.fell,gap=gap);break
        trace=np.stack(buffer);end=snap(e)[0]
        row=dict(tag=tag,i=d['i'],start=d['tick'],initial=d['legal'],side=d['side'],split='train',nsub=round(x.time/DT),first=first,
              min_gap=gap,valid=first is None and e.tick==d['tick']+stop+500,handed=handed,
              trace=arr(trace),end=arr(end),tail=None if handed is None else x.time-handed)
        captures.append(row)
    assert captures[0]==captures[1]
    if row['valid']:assert abs(row['tail']-10.)<1.e-8 and not e.fell and gap>=-1.e-8
    path=Path(folder)/tag/f"{d['i']:02}.npz"
    compressed(path,trace=trace,dz=dz,end=end)
    return dict(row,archive=sha(path),repeat=True)
def treatment(tag,pool):
    assert require_worker() in ('A','B')
    root=Path('logs','native-'+tag)
    while not (root/'summary.json').exists():
        check()
        if b'Traceback' in Path('logs/native-control.log').read_bytes():raise RuntimeError('missing physical sample')
        time.sleep(45)
    q=read(root/'summary.json')
    assert q['source']==sha('src/native_control.py') and q['repeat'] and q['split']=='train' and q['teacher'] is False
    assert q['files']['checks.npz']==sha(root/'checks.npz')
    p=Path('servers',tag[6],'output/candidates',tag,'latest.npz')
    assert sha(p)==q['policy']
    dest=Path('logs','release-'+tag);dest.mkdir(exist_ok=True)
    if (dest/'summary.json').exists():
        prev=read(dest/'summary.json')
        assert prev['source']==sha('src/impact_release.py') and prev['experiment']==sha(root/'summary.json')
        return
    with np.load(root/'checks.npz') as a:
        use=a['use'];c=a['coef'];out=a['results'].reshape(len(c),len(use),-1);valid=a['valid'].reshape(len(c),len(use))
        assert list(use)==q['confirm'] and not np.any(c[0]) and len(c)==7
    # The criterion below is applied only to training windows and never to the development score.
    def value(k):
        good=valid[k];r=out[k,good]
        if not good.any():return 1.e8
        return float(np.mean([np.mean(energy(x,b)**2) for x,b in zip(r,out[0,good],strict=True)])+2.4*(1.-good.mean()))
    scores=[value(k) for k in range(len(c))];choice=int(np.argmin(scores))
    w=weights(p)
    ids=q['training']+q['confirm']
    assert len(set(ids))==len(ids)
    docs=[t for t in q['records'] if t['i'] in ids]
    jobs=list(pool.map(example,[(d['i'],d['side'],w) for d in docs]))
    assert all(j['admitted'] and j['legal']==d['legal'] and j['tick']==d['tick'] for d,j in zip(docs,jobs,strict=True))
    pairs=[('base',0)]
    if choice:pairs.append(('change',choice))
    results=list(pool.map(verify_release,[(key,d,w,c[k],dest) for key,k in pairs for d in jobs]))
    tests={}
    for name,k in pairs:
        rows=[r for r in results if r['tag']==name]
        tests[name]=dict(valid=sum(r['valid'] for r in rows),n=len(rows),hard=sum(r['min_gap']<-1.e-8 for r in rows),
              falls=sum(bool(r['first'] and r['first']['fall']) for r in rows),passed=[r['i'] for r in rows if r['valid']])
    goodcases=set(tests['base']['passed'])&set(tests.get('change',{}).get('passed',[]))
    measured=[int(i) for i,flag in zip(use,valid[choice]) if i in goodcases and flag]
    put(dest/'summary.json',dict(tag=tag,source=sha('src/impact_release.py'),experiment=sha(root/'summary.json'),actor=q['policy'],
        split='train',candidates=scores,choice=choice,pairs=tests,measured=measured,rows=results,ppo=False,teacher=False,
        nsub=sum(2*r['nsub'] for r in results)+sum(d['steps'] for d in jobs),reference=q['ref'],target=arr(c[choice])))
    print(tag,choice,len(measured),[(k,v['valid'],v['hard'],v['falls'],v['n']) for k,v in tests.items()],flush=True)
if __name__=='__main__':
    with concurrent.futures.ProcessPoolExecutor(4,mp_context=multiprocessing.get_context('fork'),initializer=init_worker) as pool:
        for key in ('cycle-A-00185','cycle-B-00061'):treatment(key,pool)
