"""Restart an interrupted training diagnostic from durable populations. Never use historical scores for selection on a new host."""
from host_gate import require_worker
require_worker()
from joint_response import *
from tasks import WORK,check,pressure
import fcntl
BUNDLE=Path('work/mac-transition-20270101')
OLD=BUNDLE/'logs/joint-motion-cycle-A-00185'
NEW=Path('logs/resumed-cycle-A-00185')
def checkpoint():
    require_worker('B')
    for line in (BUNDLE/'TRANSFER.sha256').read_text().splitlines():
        digest,key=line.split(None,1)
        p=BUNDLE/key
        if p.resolve().is_relative_to(BUNDLE.resolve()) and not p.is_symlink() and sha(p)==digest:continue
        raise RuntimeError('interrupted batch integrity')
    progress=read(OLD/'progress.json')
    assert progress['generation']==59 and not (OLD/'fit-059.json').exists()
    return progress
def prior_group(key,config,beta):
    m=read(OLD/(key+'.json'));file=OLD/(key+'.npz')
    assert m['raw']==sha(file) and m['spec']['directions']==arr(beta)
    assert set(m['spec']['ids'])<=set(config['normal'][:-20])
    with np.load(file,allow_pickle=False) as z:
        assert arr(z['coeff'])==m['spec']['params']
        output=[]
        for i,coef in enumerate(z['coeff']):
            rows=m['rows'][4*i:4*i+4]
            assert [r['i'] for r in rows]==m['spec']['ids']
            assert all(r['hash']==arr(bank('train')['state'][r['i']]) and r['split']=='train' for r in rows)
            a=[(r,z['native'][2*i+k] if r['valid'] else None) for k,r in enumerate(rows[:2])]
            a.extend((r,z['exchange'][2*i+k] if r['ok'] else None) for k,r in enumerate(rows[2:]))
            cost,err=joint_error(a,config)
            output.append(dict(value=cost,residual=err,coeff=coef))
    return output
def advance_group(elite,tests,vel,scale):
    j=min(range(len(tests)),key=lambda j:tests[j]['value'])
    p=tests[j]
    if p['value']<elite['value'] and p['residual'] is not None:
        vel=.63*vel+.72*(p['coeff']-elite['coeff'])
        scale*=1.065 if j<24 else .989
        elite=p
    else:vel=.61*vel;scale*=.814
    return elite,vel,float(np.clip(scale,.009,.15))
def recover(config,beta,M,rng):
    # The coefficients of every earlier search were persisted. Read them as proposals, never rerun that search.
    keep=[np.zeros(DIM)];used=0
    for j in range(8):
        elite=min(prior_group(f'start-{j:02d}',config,beta),key=lambda v:v['value'])
        vel=np.zeros(DIM);scale=config['step']
        for g in range(8*j,min(59,8*j+8)):
            trials=prior_group(f'plus-{g:03d}',config,beta)+prior_group(f'fit-{g:03d}',config,beta)
            assert len(trials)==32
            elite,vel,scale=advance_group(elite,trials,vel,scale);used+=len(trials)
        keep.append(elite['coeff'])
    raw=prior_group('plus-059',config,beta)
    assert len(raw)==24
    rest=cf.restrict(np.clip(predict(elite,raw,vel,scale,rng),-3.,3.),M,config['radius'])
    best=min(raw,key=lambda v:v['value'])
    return unique(keep),elite['coeff'],best['coeff'],rest,scale,vel,used+len(raw)
def resume(pool):
    progress=checkpoint();NEW.mkdir(exist_ok=True)
    if (NEW/'summary.json').exists():
        r=read(NEW/'summary.json')
        assert r['host']=='B' and all(sha(NEW/k)==v for k,v in r['files'].items())
        return
    ref=templates();v=read('queue/stride.json');a=v['normal'];bench=a[14:24]
    parent=Path('work/migration-input/cycle-A-00185/latest.npz');w=weights(parent)
    assert read(parent.with_name('receipt.json'))['files']['latest.npz']==sha(parent)
    c=settings(parent,v,0,67183)
    c.update(actor='cycle-A-00185',micro=.98,epochs=64,window=8,step=.082,steer=.12,radius=.234,frames=284,normal=a,
        target=arr(ref),source=sha(BUNDLE/'src/joint_response.py'),triple=sha(BUNDLE/'src/three_strikes.py'),outer=sha(BUNDLE/'src/impact_run.py'))
    expected=hashlib.sha256(jsonstr(c).encode()).hexdigest()
    assert all(read(f)['spec']['plan']==expected for f in OLD.glob('*.json') if f.stem!='progress')
    with np.load(OLD/'basis.npz') as z:beta=z['basis'];M=z['metric']
    rng=np.random.default_rng(67183059)
    keep,prior,best,fits,scale,vel,reused=recover(c,beta,M,rng)
    last=read(OLD/'plus-059.json');ids=last['spec']['ids']
    assert len(ids)==4 and set(ids).isdisjoint(bench)
    meta=dict(scope='A1-R',host=H,role='training diagnostic',actor=c['actor'],parent=c['parent'],checkpoint=progress,
        restored_proposals=reused,resume='new samples at the saved search boundary',seed=67183059,first_missing='fit-059',
        prior=sha(BUNDLE/'TRANSFER.sha256'),retained=arr(np.stack(keep)),historical_score_for_gate=False,ppo=False,code=sha('src/joint_continue.py'))
    put(NEW/'recovery.json',meta)
    print('checked',reused,'saved proposals, continuing fit-059 at',ids,flush=True)
    pair=list(pool.map(nc.example,[(i,r['side'],w) for i,r in zip(ids[:2],last['rows'][:2],strict=True)]))
    assert all(d['admitted'] for d in pair) and len({d['side'] for d in pair})==2
    count=sum(d['steps'] for d in pair)
    c.update(source=sha('src/joint_response.py'),triple=sha('src/three_strikes.py'),outer=sha('src/impact_run.py'),resume=sha(NEW/'recovery.json'))
    def query(key,z):
        nonlocal count
        check();require_worker('B')
        r,ns,n=evaluate_group(pool,key,z,pair,ids[2:],w,beta,ref,c,NEW)
        count+=ns
        return r
    # Re-anchor on Linux at identical legal start ids. The historical panel and the current one stay separate.
    shadow=query('platform-anchor',[prior,best,np.zeros(DIM)])
    pending=query('fit-059',fits)
    elite=min(shadow+pending,key=lambda t:t['value'])
    trial=[]
    for k in range(60,64):
        elite,vel,scale,record=step_search(lambda mode,z:query(f'{mode}-{k:03d}',z),elite,rng,k%8,M,vel,scale,c)
        trial.append(record)
        put(NEW/'progress.json',dict(host=H,at=time.time(),generation=k+1,physical=count,record=record))
    keep=unique(keep+[elite['coeff']])
    params=unique(keep+[g*z for z in keep[1:] for g in [.44,.76]])
    def verify(z,n):
        nonlocal count
        file=NEW/f'check-{n}.npz';record=file.with_suffix('.json')
        if record.exists():
            r=read(record)
            assert r['raw']==sha(file) and r['params']==arr(z)
            count+=r['sub'];return r['items']
        rows=[]
        for j,coef in enumerate(z):
            check();require_worker('B')
            mark=NEW/f'confirm-{n}-{j:02d}.json';data=mark.with_suffix('.npz')
            if mark.exists():
                rec=read(mark)
                assert rec['raw']==sha(data) and rec['params']==arr(coef)
                with np.load(data) as d:rows.extend([(r,y if r['ok'] else None) for r,y in zip(rec['rows'],d['contacts'],strict=True)])
            else:
                hits=list(pool.map(sample,[(i,n,apply(w,beta,coef)) for i in bench]))
                assert all(r['split']=='train' and r['i']==i and r['hash']==arr(bank('train')['state'][i]) for (r,y),i in zip(hits,bench,strict=True))
                compressed(data,contacts=[y if y is not None else np.zeros((2,9,18)) for r,y in hits])
                put(mark,dict(raw=sha(data),params=arr(coef),rows=[r for r,y in hits]));rows.extend(hits)
        sub=sum(r['nsub'] for r,y in rows);count+=sub
        compressed(file,parameters=z,contacts=[y if y is not None else np.zeros((2,9,18)) for r,y in rows])
        out=[dict(index=j,stats=summarize(g),value=score_group(g,c),raw=[r for r,y in g]) for j in range(len(z)) if (g:=rows[j*10:j*10+10])]
        put(record,dict(items=out,sub=sub,raw=sha(file),params=arr(z)))
        return out
    short=verify(params,686)
    options=[r for r in short[1:] if r['stats']['hard']==0 and r['stats']['valid']>=8 and r['stats']['safe']>=short[0]['stats']['safe']-1]
    selected=[0]+[r['index'] for r in sorted(options,key=lambda r:r['value'])[:5]]
    long=verify([params[k] for k in selected],1500)
    put(NEW/'summary.json',dict(meta,split='train',settings=c,bench=bench,physical=count,selected=selected,short=short,long=long,
         files={p.name:sha(p) for p in NEW.glob('*.npz')},tail=trial,at=time.time()))
    print('resumed study complete',H,count,flush=True)
def main():
    h=require_worker()
    if sys.argv[1:]!=['--resume' if h=='B' else '--fresh']:raise SystemExit('B resumes A185, A starts the unrun B67 study.')
    with lock(WORK/'joint-aux.lock'):
        check()
        assert read('state.json')['stage']=='R1_R2' and not Path('output/approved-bare.json').exists()
        while pressure()['free_MiB']<4200:check();time.sleep(30)
        os.sched_setscheduler(0,os.SCHED_IDLE,os.sched_param(0))
        assert os.sched_getscheduler(0)==os.SCHED_IDLE
        print('verified',h,'idle priority',time.time(),flush=True)
        with concurrent.futures.ProcessPoolExecutor(2,mp_context=multiprocessing.get_context('fork'),initializer=init_worker) as pool:
            if h=='B':resume(pool)
            else:investigate(pool,'cycle-B-00067',1)
if __name__=='__main__':main()
