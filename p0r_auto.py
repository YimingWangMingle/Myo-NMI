"""Time and spend limits for one run. Linux process groups are never reused."""
import os,time,sys,json,math,hashlib,signal,subprocess as sp,tempfile,shutil,fcntl
from datetime import datetime,timezone,timedelta
from pathlib import Path

TZ=timezone(timedelta(hours=8))
HARD=int(datetime.fromisoformat('2026-12-27T08:00:00+08:00').timestamp())
BASE=Path(__file__).resolve().parent
def iso(t=None):return datetime.fromtimestamp(time.time() if t is None else t,TZ).isoformat(timespec='seconds')
def root():return Path(os.environ['RUN']).resolve()
def get(path,default=None):return json.loads(path.read_text()) if path.exists() else default
def dump(path,obj,raw=False):
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile('w',dir=path.parent,delete=False) as f:
        f.write(obj if raw else json.dumps(obj,ensure_ascii=False,allow_nan=False,sort_keys=True,indent=2,default=lambda v:v.item()))
        f.flush();os.fsync(f.fileno())
    os.replace(f.name,path)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def fingerprint(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True,allow_nan=False).encode()).hexdigest()
def price(c,t):
    return round(c['spent']+sum(math.ceil(max(0,t-p['from'])/p['unit'])*p['unit']*p['hour']/3600 for p in c['hosts']),8)
def limits(c):
    assert len(c['hosts'])==2 and 0<=c['spent']<=10 and c['deadline']==HARD
    for h in c['hosts']:assert h['unit']>0 and h['hour']>=0 and h['from']<=time.time()
    first=min(h['from'] for h in c['hosts'])
    lo,hi=first,HARD
    while lo<hi:
        mid=(lo+hi+1)//2
        if price(c,mid)<=10:lo=mid
        else:hi=mid-1
    return min(HARD,lo,c.get('earlier',HARD))
def control(r):
    c=get(r/'control.json')
    if not c or c['run_id']!=r.name:raise ValueError('invalid run id')
    if c.get('test'):
        assert os.environ.get('P0R_TEST')=='1' and str(r).startswith('/tmp/p0r-')
    else:
        assert c['deadline']==HARD and c['end']==limits(c) and c['end']<=HARD
        assert sha(r/'control.json')==(r/'control.sha').read_text().strip()
    return c
def preflight(file):
    c=get(Path(file))
    r=root()
    assert c['run_id']==r.name and 'test' not in c
    c.update(end=limits(c),freeze=300,grace=60,kill=10)
    if time.time()>=c['end']-300:raise SystemExit('expired, refused')
    if (r/'control.json').exists():
        assert control(r)==c
    else:
        r.mkdir(parents=True,exist_ok=True)
        dump(r/'control.json',c)
        dump(r/'control.sha',sha(r/'control.json'),True)
        for p in ('control.json','control.sha'):(r/p).chmod(0o400)
    print('cutoff',iso(c['end']),'max',price(c,c['end']),sha(r/'control.json'))
def allow(reserve=0,new=False,r=None):
    r=r or root()
    c=control(r)
    if any((r/k).exists() for k in ('STOP','PAUSED_AWAITING_USER','PASSED')):return False
    return time.time()+reserve < c['end']-(c['freeze'] if new else c['grace'])
def gate(reserve=0,new=False):
    if os.environ.get('P0R_ACTIVE') and not allow(reserve,new):
        raise TimeoutError('dispatch closed')
def members(r,meta):
    # Guard against PID recycling, including orphan groups after a coordinator failure.
    for d in Path('/proc').glob('[0-9]*'):
        try:
            pid=int(d.name)
            if os.getpgid(pid)!=meta['pgid'] or os.getsid(pid)!=meta['pgid']:continue
            fields=(d/'stat').read_text().rsplit(')',1)[1].split()
            if fields[0]=='Z' or int(fields[19])<meta['birth']:continue
            if ('P0R_GROUP='+meta['id']).encode() in (d/'environ').read_bytes().split(b'\0'):yield pid
        except (ProcessLookupError,FileNotFoundError,PermissionError):continue
def stop_group(r,meta,sig):
    if list(members(r,meta)):
        try:os.killpg(meta['pgid'],sig)
        except ProcessLookupError:pass
def summary(r,reason,exited):
    c=control(r); now=time.time()
    flag='PASSED' if (r/'verified-pass.json').exists() else 'PAUSED_AWAITING_USER'
    best=get(r/'leader.json',{})
    stats=get(r/'stats.json',{})
    report=dict(at=iso(now),state=flag,exited=exited,host=os.environ.get('H'),run=r.name,stop=reason,
                deadline=iso(c['end']),estimated_yuan=price(c,min(now,c['end'])),best=best,stats=stats,
                evaluation=get(r/'decision.json','未运行'))
    dump(r/'status.json',report)
    if exited:dump(r/flag,iso(),True)
    dump(r/'MORNING_REPORT.md','# P0-R '+r.name+' · '+str(report['host'])+'\n\n'+flag+'\n\n停止于 '+iso(now)+
        '，'+reason+'。进程组已退出 '+str(exited)+'。未释放主机，云端计费以平台为准。\n\n```json\n'+
        json.dumps(report,ensure_ascii=False,indent=2)+'\n```\n',True)
    dump(r/'STATE.md','\n'.join([r.name+' '+flag,'停止 '+iso()+' '+reason,'截止 '+iso(c['end']),
        '本轮费用估算 '+str(report['estimated_yuan']),'进度 '+json.dumps(stats,ensure_ascii=False)[:450],
        '候选 '+str(best.get('id'))+' '+str(best.get('checkpoint')),'下一步仅查看 python src/p0r_auto.py status',
        '恢复需要用户另行授权和新时限。'])+'\n',True)
    return report
def supervise(r,args):
    c=control(r)
    lock=(r/'guard.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if not allow(new=True,r=r):raise SystemExit('expired or stopped')
    if (r/'group.json').exists():raise SystemExit('previous dispatch exists')
    env=dict(os.environ,RUN=str(r),P0R_ACTIVE='1',P0R_GROUP=os.urandom(16).hex())
    cmd=[sys.executable,'-c','import os,sys; assert sys.stdin.readline().strip()=="GO";os.execv(sys.argv[1],sys.argv[1:])',*args]
    child=sp.Popen(cmd,env=env,start_new_session=True,stdin=sp.PIPE)
    birth=int(Path(f'/proc/{child.pid}/stat').read_text().rsplit(')',1)[1].split()[19])
    meta=dict(id=env['P0R_GROUP'],pgid=child.pid,birth=birth,started=iso(),command=args)
    dump(r/'group.json',meta)
    def request(*a):dump(r/'STOP','manual stop',True)
    for sig in (signal.SIGHUP,signal.SIGTERM,signal.SIGINT):signal.signal(sig,request)
    child.stdin.write(b'GO\n');child.stdin.close()
    reason='coordinator exit'
    force=None
    while True:
        rc=child.poll();now=time.time()
        if rc is not None and not list(members(r,meta)):
            if not force:reason=(r/'STOP').read_text()[:130] if (r/'STOP').exists() else ('completed' if rc==0 else 'worker exit '+str(rc))
            break
        if now>=c['end']-c['freeze'] and not (r/'FREEZE').exists():dump(r/'FREEZE',iso(),True)
        if not force and (rc is not None or (r/'STOP').exists() or now>=c['end']-c['grace']):
            reason='deadline or budget' if now>=c['end']-c['grace'] else ('stop' if (r/'STOP').exists() else 'orphan cleanup')
            dump(r/'STOP',reason,True)
            force=min(now+max(.2,c['grace']-c['kill']),c['end']-c['kill'])
            stop_group(r,meta,signal.SIGTERM)
        if force and now>=force:stop_group(r,meta,signal.SIGKILL)
        if now>=c['end']:break
        time.sleep(.04 if c.get('test') else .8)
    exited=not list(members(r,meta))
    summary(r,reason,exited)
    return exited
def selftest():
    os.environ['P0R_TEST']='1'
    with tempfile.TemporaryDirectory(prefix='p0r-') as d:
        r=Path(d)
        t=time.time()
        c=dict(run_id=r.name,test=True,end=t-1,freeze=1,grace=.65,kill=.22,hosts=[],spent=0)
        dump(r/'control.json',c)
        assert not allow(r=r)
        c.update(end=t+2.4)
        dump(r/'control.json',c)
        dump(r/'ckpt.json',{'saved':17})
        assert supervise(r,[sys.executable,'-c','import signal,time;signal.signal(signal.SIGTERM,signal.SIG_IGN);time.sleep(30)'])
        assert not allow(r=r) and (r/'MORNING_REPORT.md').is_file()
        assert time.time()-t<4 and get(r/'status.json')['exited']
        shutil.copyfile(r/'ckpt.json',r/'restored')
        assert sha(r/'ckpt.json')==sha(r/'restored')
        print('PASS expired, running, kill, restart, restore, summary')
if __name__=='__main__':
    os.umask(0o077)
    cmd=sys.argv[1]
    if cmd=='selftest':selftest()
    elif cmd=='preflight':preflight(sys.argv[2])
    elif cmd=='start':supervise(root(),[sys.executable,str(BASE/'p0r_queue.py'),*sys.argv[2:]])
    elif cmd=='pause':dump(root()/'STOP','manual pause',True)
    elif cmd=='status':print(json.dumps(get(root()/'status.json',get(root()/'stats.json',{})),ensure_ascii=False))
    elif cmd=='summary':
        print((root()/'MORNING_REPORT.md').read_text() if (root()/'MORNING_REPORT.md').exists() else 'running')
    elif cmd=='resume':
        if len(sys.argv)!=4 or sys.argv[2]!='--new-authorization':raise SystemExit('new authorization and distinct run required')
        prior=Path(sys.argv[3]).resolve()
        assert prior!=root() and get(prior/'status.json')['exited'] and allow(new=True)
        supervise(root(),[sys.executable,str(BASE/'p0r_queue.py'),'--prior',str(prior)])
    else:raise SystemExit('unknown operation')

