"""Linux-only project CPU accounting and budget checks."""
from common import *
import math,threading,resource
G=Path('/sys/fs/cgroup')

def val(p,default=''):
    try:return p.read_text().strip()
    except OSError:return default

def cpus(s):
    ids=set()
    for r in s.split(','):
        if not r:continue
        i,*j=map(int,r.split('-'));ids.update(range(i,(j or [i])[0]+1))
    return ids

def capacity():
    allowed=set(os.sched_getaffinity(0));ids=allowed.copy()
    quota=float('inf')
    member=next((l[3:] for l in val(Path('/proc/self/cgroup')).splitlines() if l.startswith('0::')),'/')
    d=G/member.lstrip('/') if '..' not in member.split('/') else G
    paths=[p for p in (d,*d.parents) if p==G or G in p.parents]
    for p in paths+[G/'cpuset']:
        s=val(p/'cpuset.cpus.effective') or val(p/'cpuset.cpus')
        if s:ids&=cpus(s)
        q=val(p/'cpu.max').split()
        if q and q[0]!='max':quota=min(quota,int(q[0])/int(q[1]))
    q=int(val(G/'cpu/cpu.cfs_quota_us','-1'))
    if q>0:quota=min(quota,q/int(val(G/'cpu/cpu.cfs_period_us')))
    n=min(len(ids),quota)
    if n<=0:raise ValueError('empty cpuset')
    return dict(affinity=len(allowed),permitted=sorted(ids),quota=None if quota==float('inf') else quota,
                capacity=n,workers=math.ceil(n))

def measure():
    hz=os.sysconf('SC_CLK_TCK')
    def tree(pid):
        try:
            parts=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
            cpu=sum(int(parts[k]) for k in (11,12,13,14))/hz
            rss=int(parts[21])*os.sysconf('SC_PAGE_SIZE')
            for kid in val(Path(f'/proc/{pid}/task/{pid}/children')).split():
                c,r=tree(int(kid));cpu+=c;rss+=r
            return cpu,rss
        except (OSError,IndexError):return 0.,0
    return tree(os.getpid())

def lease(margin=120):
    meta=read(ROOT/'ops/lease.json')
    left=meta['stop']-time.time()
    if left<=margin or (ROOT/'STOP').exists():raise InterruptedError('budget or stop')
    if shutil.disk_usage(ROOT).free<P['resources']['minimum_free_GiB']*2**30:raise OSError('disk reserve')
    return left

def pressure():
    d=dict(x.split()[:2] for x in val(Path('/proc/meminfo')).splitlines() if x)
    s=dict(x.split()[:2] for x in val(G/'cpu.stat').splitlines() if x)
    return dict(free_MiB=int(d.get('MemAvailable:',0))//1024,swap_MiB=(int(d.get('SwapTotal:',0))-int(d.get('SwapFree:',0)))//1024,
                cgroup_throttled_us=int(s.get('throttled_usec',0)))

class Monitor:
    def __init__(self,file):
        self.start=time.monotonic();self.file=file;self.c=capacity()
        self.last=self.start;self.cpu=measure()[0];self.steps=0
        self.window=P['resources']['window_s']
    def record(self,n,active,reason='',force=False):
        now=time.monotonic();dt=now-self.last
        if not force and dt<self.window:return
        cpu,rss=measure()
        util=(cpu-self.cpu)/(dt*self.c['capacity'])
        row=dict(t=time.time(),window_s=dt,project_cpu=util,active=active,
                 rss_MiB=rss/2**20,env_steps=n,completed_steps_s=(n-self.steps)/dt,
                 **self.c,**pressure(),reason=reason or ('audit' if util<.95 else 'busy'))
        self.file.parent.mkdir(parents=True,exist_ok=True)
        with self.file.open('a') as f:f.write(json.dumps(row)+'\n')
        put(self.file.with_suffix('.heartbeat'),row)
        self.last=now;self.cpu=cpu;self.steps=n
        return row
