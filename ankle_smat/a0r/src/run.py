#!/usr/bin/env python3
"""Only A0-R tasks can be admitted. Use a clean process per kit, a shared pinned plan and single-writer leases."""
from base import *
import argparse,multiprocessing as mp,math,shutil,traceback,resource
from resources import capacity,pressure,measure,val
from closed import simulate,migrate
from mechanics import static,dynamic,convergence
LOG=ROOT/'logs';PH=sha('protocol.yaml');OUT=ROOT/'out'/PH
PLAN=ROOT/'plan.json';STATUS=LOG/'status.json'
def freeze():
    assert not Path('STOPPED_AFTER_A0R').exists()
    plan={r:[] for r in 'AB'}
    for r in plan:
        ids=list(range('AB'.index(r),24,2));prefer='11' if r=='A' else '14'
        vs=[prefer,'14' if r=='A' else '11']
        for i in ids:
            for v in vs:plan[r].append(['migration',v,i])
        for i in range(8):
            v=prefer if i<6 else vs[1]
            plan[r].append(['static',v,i])
        for k in ('A0','A56'):
            for i,u in enumerate(('capacity','release','constant','phase','hold','zero','repeat')):
                v=vs[(i+(k=='A56'))%2];plan[r].append(['dynamic',v,k,u])
            for mult in (2,4):plan[r].append(['converge',prefer,k,mult])
        for i in ids:
            for cid in ([1,2,7,8,5,4,6,3] if r=='A' else [2,1,8,7,5,6,4,3]):
                plan[r].append(['closed',C[cid-1][:2],cid,i])
    keys=[name(t) for a in plan.values() for t in a]
    assert len(keys)==len(set(keys))==292
    put(PLAN,plan)
    files=['plan.json','protocol.yaml']+[str(p) for d in ['inputs','runtime','reference'] for p in sorted(Path(d).rglob('*')) if p.is_file() and not p.name.startswith('.')]
    files+=['src/'+f+'.py' for f in ['prepare','base','closed','mechanics','test_a0r','run']]
    assert not list(OUT.rglob('*.json'))
    put('lock.json',dict(protocol=PH,files={p:sha(p) for p in files},utc=time.time(),entry='--resume --stop-after A0-R'))
def name(task):
    return '-'.join(f'{x:02}' if isinstance(x,int) else x for x in task)
def log(name,data):
    with (LOG/name).open('a') as f:f.write(json.dumps(data,default=lambda x:x.item(),allow_nan=False)+'\n')
def guard():
    assert not Path('STOPPED_AFTER_A0R').exists() and not Path('STOP').exists()
    if H in 'AB':
        assert (ROOT.parent.parent/'ankle_smat/ankle-v1.1/STOP').is_file()
        assert time.time()+900<read('inputs/lease.json')['stop'] and shutil.disk_usage(ROOT).free>8*1024**3
def memory():
    cg=Path('/sys/fs/cgroup')
    def first(files):
        return next((val(cg/f) for f in files if val(cg/f)),'?')
    return dict(**pressure(),memory_limit=first(['memory.max','memory/memory.limit_in_bytes','memory.limit_in_bytes']),
      memory_current=first(['memory.current','memory/memory.usage_in_bytes','memory.usage_in_bytes']),
      cpuset=first(['cpuset.cpus.effective','cpuset/cpuset.cpus']),cpu_stat=first(['cpu.stat','cpu/cpu.stat']),
      maxrss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,**capacity())
def work(task):
    kind,v,*args=task;key=name(task)
    assert task in read(PLAN)['A']+read(PLAN)['B']
    p=OUT/(key+'.json');file=p.with_suffix('.npz');start=time.time()
    def beat(s):put(LOG/'heart'/(key+'.json'),dict(last=time.time(),pid=os.getpid(),sim_s=s))
    with lock(LOG/'locks'/key):
        guard()
        if p.exists():
            prev=read(p);assert prev['archive']==sha(file) and prev['lock']==sha('lock.json')
            return
        beat(0)
        assert 'ankle' not in sys.modules
        if kind=='migration':r=migrate(v,*args,file)
        elif kind=='static':r=static(v,*args,file,beat)
        elif kind=='dynamic':r=dynamic(v,*args,file,beat)
        elif kind=='converge':r=convergence(v,*args,file,beat)
        elif kind=='closed':
            assert C[args[0]-1].startswith(v)
            r=simulate(*args,file,90,beat)
        else:raise ValueError(task)
        digest=sha(file)
        put(p,dict(task=task,role=H,protocol=PH,lock=sha('lock.json'),archive=digest,size=file.stat().st_size,start=start,wall=time.time()-start,
              result=r,training_steps=0,weights=sha(T/'latest.npz'),sources=read('inputs/versions.json')[v]))
        beat(r.get('elapsed_s',r.get('seconds')))
def child(t):
    try:work(t)
    except BaseException:
        log('errors.jsonl',dict(time=time.time(),key=name(t),error=traceback.format_exc()[-2000:]))
        raise
def probe(item):
    # One process never imports both vendor versions.
    cid,i=item
    return simulate(cid,i,None,1.6)['elapsed_s']
def args_run(*args):
    subprocess.run([sys.executable,'-B',*args],check=True)
def pre():
    guard();validate()
    order=['11','14'] if H=='A' else ['14','11']
    args_run('src/base.py','checkpoint')
    for v in order:
        args_run('src/base.py',v)
        with open(LOG/(H+'-'+v+'-adapter.log'),'w') as f:
            subprocess.run([sys.executable,'-B','src/test_a0r.py'],stdout=f,stderr=f,env=dict(os.environ,KIT=v),check=True)
    assert read(LOG/f'{H}-11-pre.json')['frozen']==read(LOG/f'{H}-14-pre.json')['frozen']
    n=capacity()['workers'];rates=[];pos=0
    for w in sorted(set([max(1,n-2),n])):
        t=time.monotonic()
        tapes=[([7,6][k%2],(k+pos)%24) for k in range(w)]
        with mp.get_context('fork').Pool(w,maxtasksperchild=1) as pool:secs=sum(pool.map(probe,tapes,chunksize=1))
        wall=time.monotonic()-t;pos+=w
        rates.append(dict(width=w,sim_s=secs,wall_s=wall,speed=secs/wall))
    put(LOG/'ready.json',dict(at=time.time(),lock=sha('lock.json'),env=memory(),bench=rates,role=H,protocol=PH,training_steps=0))
    print('short regressions passed',H,rates)
def runner():
    guard();validate()
    assert read(LOG/'ready.json')['lock']==sha('lock.json')
    assert read('work/approved.json')==dict(lock=sha('lock.json'),both_cross_checked=True)
    ctx=mp.get_context('fork');width=capacity()['workers'];maxw=width
    plan=read(PLAN)[H];added=[];donated=[];completed=[];fail=[];tries={};active={};previous=-1
    for y in (LOG/'handoff').glob('*.json'):
        j=read(y);(donated if j['from']==H else added).append(j['index'])
    for t in read(PLAN)['B' if H=='A' else 'A']:
        if t[0]=='closed' and t[-1] in added:plan.append(t)
    for t in plan:
        p=OUT/(name(t)+'.json')
        if p.exists():assert read(p)['archive']==sha(p.with_suffix('.npz'));completed.append(name(t))
    t0=last=time.monotonic();cpu=measure()[0];s0=0.;low=0;reason='work';seen={};moved=set()
    pending=[t for t in plan if name(t) not in completed and not (t[0]=='closed' and t[-1] in donated)]
    stages=['migration','static','dynamic','converge','closed']
    def status(stop=False):
        nonlocal s0,low,width,reason,last,cpu
        now=time.monotonic()
        if now-last>=60 or stop:
            sec=0.
            for k in completed+list(active):
                f=LOG/'heart'/(k+'.json')
                if f.exists():sec+=read(f)['sim_s']
            c,rss=measure();dt=now-last;mem=memory();util=(c-cpu)/dt/mem['capacity']
            low=low+1 if util<.95 and dt>=60 else 0
            reason='tail' if not pending else 'parallel'
            if mem['free_MiB']<900 or mem['swap_MiB']>initial_swap+128:
                width=max(1,width-1);reason='memory pressure'
            elif low>=2 and pending:
                width=min(maxw,width+1)
                reason='review: capacity restored or all allocated slots busy, inspect cgroup and queue'
            elif width<maxw and pending:width+=1
            log('cpu.jsonl',dict(at=time.time(),seconds=dt,cpu_s=c-cpu,utilization=util,completed=len(completed),live=len(active),queued=len(pending),width=width,reason=reason,rss=rss,
                    sim_s_per_s=(sec-s0)/dt,low_windows=low,**mem))
            s0=sec;last=now;cpu=c
        put(STATUS,dict(role=H,phase='verified-local' if stop and not fail else 'failures' if stop else 'running',time=time.time(),
            seconds=now-t0,done=len(completed),failed=fail,active=list(active),pending=len(pending),claimed=added,donated=donated,parallel=width,
            blocks=[i for i in range(24) if sum(t[0]=='closed' and t[-1]==i for t in pending)==8],
            training=0,stop_after=P['stop_after'],protocol=PH,attempts=sum(tries.values()),closed=sum(k.startswith('closed') for k in completed)))
    initial_swap=memory()['swap_MiB']
    while pending or active:
        guard()
        for k,(p,t,start) in list(active.items()):
            if p.is_alive():
                stamp=LOG/'heart'/(k+'.json')
                if time.time()-max(start,stamp.stat().st_mtime if stamp.exists() else 0)>360:
                    p.terminate();log('retries.jsonl',dict(task=k,reason='stale heartbeat',at=time.time()))
                continue
            p.join();active.pop(k)
            if p.exitcode or not (OUT/(k+'.json')).exists():
                log('retries.jsonl',dict(at=time.time(),key=k,attempt=tries[k],code=p.exitcode))
                if tries[k]<=P['resources']['retry']:pending.append(t)
                else:fail.append(k)
            else:completed.append(k)
        # A full unclaimed closed-loop start can move only on a donor acknowledgement.
        for f in (ROOT/'work').glob('handoff-*.json'):
            if f.name in moved:continue
            a=read(f);i=a['index'];assert a['protocol']==PH
            if a['from']==H:
                if sum(t[0]=='closed' and t[-1]==i for t in pending)!=8:continue
                pending=[t for t in pending if t[0]!='closed' or t[-1]!=i];donated.append(i)
            else:
                assert a.get('ack') and a['from'] in 'AB'
                if i not in added:
                    pending.extend(t for t in read(PLAN)[a['from']] if t[0]=='closed' and t[-1]==i);added.append(i)
            put(LOG/'handoff'/f.name,dict(a,ack=True));moved.add(f.name)
        while pending and len(active)<width:
            t=pending[0]
            if t[0] in ('static','dynamic','closed') and any(j[1][0] in (('migration',) if t[0]=='static' else ('static',) if t[0]=='dynamic' else ('migration','static','dynamic')) for j in active.values()):break
            pending.pop(0);k=name(t);assert k not in active and k not in completed
            tries[k]=tries.get(k,0)+1
            p=ctx.Process(target=child,args=(t,));p.start();active[k]=(p,t,time.time())
        status()
        if active:time.sleep(.18)
    status(True)
    for v in ('11','14'):
        args_run('src/base.py',v,'post')
        assert read(LOG/f'{H}-{v}-pre.json')['frozen']==read(LOG/f'{H}-{v}-post.json')['frozen']
    put(LOG/'finished.json',dict(done=completed,failed=fail,lock=sha('lock.json'),train_steps=0,at=time.time()))
    if fail:raise RuntimeError(fail)
def main():
    p=argparse.ArgumentParser()
    g=p.add_mutually_exclusive_group(required=True)
    for k in ['freeze','status','short','resume','stop']:g.add_argument('--'+k,action='store_true')
    p.add_argument('--stop-after',choices=['A0-R'],default='A0-R')
    args=p.parse_args()
    if args.status:
        print(read('STOPPED_AFTER_A0R') if Path('STOPPED_AFTER_A0R').exists() else read(STATUS) if STATUS.exists() else 'ready' if (LOG/'ready.json').exists() else 'awaiting checks')
        return
    if args.freeze:freeze();return
    with lock(LOG/'run.lock'):
        if args.stop:
            assert (LOG/'finished.json').is_file()
            put('STOPPED_AFTER_A0R',dict(status='STOPPED_AFTER_A0R',auto_next=False,time=time.time(),train_steps=0));return
        assert H in ('A','B')
        if args.short:pre()
        else:runner()
if __name__=='__main__':main()
