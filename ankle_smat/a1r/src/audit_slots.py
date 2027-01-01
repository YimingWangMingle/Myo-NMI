"""Protect sampler throughput without reserving any CPU. Change only enrolled low-priority audit children."""
from host_gate import require_worker
role=require_worker()
import sys,os,time,json,fcntl,signal
from pathlib import Path as P
root=P.cwd().resolve()
def get(p):return json.loads(P(p).read_text())
def eligible(args):
    return (args==[b'-B',b'src/verify_idle.py'] or args in ([b'-B',b'src/'+method+b'_run.py',b'transition'] for method in [b'impact',b'joint']))
def worker(pid):
    p=P('/proc')/str(pid)
    if (p/'cwd').resolve()!=root or os.sched_getscheduler(pid)!=os.SCHED_IDLE:return None
    params=(p/'cmdline').read_bytes().split(b'\0')[:-1]
    if not params or not params[0].endswith(b'python') or not eligible(params[1:]):return None
    pg=os.getpgid(pid)
    if pg==pid or int((p/'stat').read_text().rsplit(')',1)[1].split()[1])!=pg:return None
    parent=P('/proc')/str(pg)
    if (parent/'cwd').resolve()!=root or (parent/'cmdline').read_bytes()!=(p/'cmdline').read_bytes():return None
    return (pid,pg,int((p/'stat').read_text().rsplit(')',1)[1].split()[19]))
def members():
    out={}
    for p in P('/proc').glob('[0-9]*'):
        try:
            key=worker(int(p.name))
            if key:out[key]=os.sched_getaffinity(key[0])
        except (OSError,ValueError,IndexError):pass
    return out
def move(key,old,new):
    pid=key[0]
    if old==new:return
    try:
        if worker(pid)!=key or os.sched_getaffinity(pid)!=old:return
        os.sched_setaffinity(pid,new)
        if worker(pid)==key:assert os.sched_getaffinity(pid)==new
    except ProcessLookupError:pass
def sampled(s):
    pool=[]
    try:
        owner=get('work/service.json')['pid']
        if (P('/proc')/str(owner)/'cwd').resolve()!=root:return {}
        leader=os.getpgid(owner)
    except (OSError,KeyError):return {}
    for p in P('/proc').glob('[0-9]*'):
        try:
            pid=int(p.name)
            if os.getpgid(pid)!=leader and pid not in s:continue
            if (p/'cwd').resolve()!=root:continue
            x,y,z=map(int,(p/'schedstat').read_text().split())
            pool.append((pid,('audit' if pid in s else 'train',x/1e9,y/1e9)))
        except (OSError,ValueError):pass
    return dict(pool)
def window(prev,after,dt):
    a,b,w,n=0.,0.,0.,0
    for pid,(tag,x,y) in after.items():
        if pid not in prev or prev[pid][0]!=tag:continue
        u=(x-prev[pid][1])/dt
        if tag=='train':
            a+=u;w+=(y-prev[pid][2])/dt;n+=int(u>.16)
        else:b+=u
    return dict(foreground=round(a,4),wait=round(w,4),audit=round(b,4),jobs=n)
def width(r,width,info,usage,cpus):
    if info['job']!='search' or time.time()-info['at']>150 or r['jobs']<cpus-1:return cpus
    if len(usage)>=2 and max(usage[-2:])<.95:return min(cpus,width+1)
    if r['wait']>1.1 and r['audit']>1.:return max(1,width//3)
    if r['wait']>.61 and r['audit']>.55:return max(1,width-1)
    if r['foreground']<.70*cpus and r['wait']<.45:return min(cpus,width+2)
    return width
def serve(rounds):
    require_worker(role)
    cores=set(get('logs/preflight.json')['capacity']['permitted'])
    assert cores==os.sched_getaffinity(0) and len(cores)>=2
    with open('work/audit-slots.lock','a') as fd:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        baseline={};ours={}
        def onstop(*args):raise InterruptedError()
        for sig in (signal.SIGINT,signal.SIGTERM):signal.signal(sig,onstop)
        now=members()
        if not rounds:
            print('eligible children',len(now),[key[0] for key in now]);return
        try:
            count=len(cores);before=sampled({k[0] for k in now});t=time.monotonic()
            for j in range(rounds):
                time.sleep(30)
                require_worker(role)
                if P('queue/after-bare.json').exists() or P('output/approved-bare.json').exists():break
                state=get('state.json')
                if state['stage']!='R1_R2':break
                now=members()
                for k,v in now.items():
                    if k not in baseline and v==cores:baseline[k]=v;ours[k]=v
                data=sampled({k[0] for k in now})
                dt=time.monotonic()-t;stats=window(before,data,dt);before=data;t=time.monotonic()
                info=get('logs/observer.json')
                with open('logs/all-processes.jsonl','rb') as f:
                    f.seek(max(0,os.fstat(f.fileno()).st_size-6000));lines=f.readlines()
                latest=[json.loads(s) for s in lines[-2:] if s.endswith(b'\n')]
                use=[s['total'] for s in latest if time.time()-s['at']<165]
                count=width(stats,count,info,use,len(cores)) if use else len(cores)
                mask=set(sorted(cores)[:count])
                for key,old in now.items():
                    if key in ours and old==ours[key]:
                        move(key,old,mask);ours[key]=mask
                print(json.dumps(dict(at=time.time(),node=role,job=info['job'],candidate=info['candidate'],eligible=len(now),
                      audit_cpus=count,any=use,steps=info['effective_steps_s'],**stats)),flush=True)
        finally:
            for key,old in list(ours.items()):move(key,old,baseline[key])
if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1] in ('inspect','pilot','watch')
    serve(dict(inspect=0,pilot=14,watch=72000)[sys.argv[1]])
