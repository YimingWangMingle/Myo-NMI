"""Independent Linux CPU accounting across service, training-only diagnostic and report groups."""
from host_gate import require_worker
role=require_worker()
import fcntl,os,time,json
from pathlib import Path as P
from collections import defaultdict
root=P.cwd().resolve()
hz=os.sysconf('SC_CLK_TCK')
def read(p):return json.loads(P(p).read_text())
def members():
    pids={}
    for p in P('/proc').glob('[0-9]*'):
        try:
            if not (p/'cwd').resolve().is_relative_to(root):continue
            name=(p/'comm').read_text().strip()
            if not name.startswith(('python','ffmpeg','ffprobe','pdfinfo')):continue
            d=(p/'stat').read_text().rsplit(')',1)[1].split()
            if d[0]=='Z':continue
            cmd=(p/'cmdline').read_bytes().split(b'\0')
            pid=int(p.name);started=int(d[19])
            if any(a.endswith((b'joint_response.py',b'joint_continue.py')) for a in cmd):label='diagnostic'
            elif name.startswith(('ffmpeg','ffprobe','pdfinfo')) or (p/'cwd').resolve().is_relative_to(root/'work'):label='archive_or_test'
            elif any(a.endswith((b'test_hosts.py',b'test_impact.py')) for a in cmd):label='test'
            elif any(a.endswith((b'verify_idle.py',b'observer.py')) for a in cmd):label='verification'
            elif any(a.endswith(b'compute_watch.py') for a in cmd):label='meter'
            else:label='service'
            # Own CPU ticks only. A training supervisor can reap a previously counted child across process groups.
            pids[(pid,label,started)]=[(int(d[11])+int(d[12]))/hz,int(d[21])*os.sysconf('SC_PAGE_SIZE')/2**20,1]
        except (PermissionError,OSError,IndexError,ValueError):pass
    return pids
def main():
    with open('work/all-processes.lock','a') as fd:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        t=time.monotonic();last=time.clock_gettime(time.CLOCK_BOOTTIME);base=members();diff=defaultdict(float);first=time.time()
        while True:
            time.sleep(1)
            now=time.clock_gettime(time.CLOCK_BOOTTIME)
            more=members()
            for k,q in more.items():
                if k in base:diff[k[1]]+=max(0.,q[0]-base[k][0])
                elif k[2]/hz>=last:diff[k[1]]+=q[0]
            base=more;last=now
            dt=time.monotonic()-t
            if dt<60:continue
            require_worker(role)
            cores=read('logs/preflight.json')['capacity']['capacity']
            assert cores==len(os.sched_getaffinity(0))
            latest=read('logs/observer.json')
            a=dict(method="own_pid_start_ticks_v2",at=time.time(),start=first,host=role,seconds=dt,cores=cores,rss_mib=sum(v[1] for v in more.values()),
                recorded_cpu_s=diff,total=sum(diff.values())/(dt*cores),active=sum(v[2] for v in more.values()),
                sample=latest['at'],job=latest['job'],candidate=latest['candidate'],effective_steps_s=latest['effective_steps_s'],
                free_mib=latest['free_MiB'],swap_mib=latest['swap_MiB'],throttle_us=latest['cgroup_throttled_us'])
            with open('logs/all-processes.jsonl','a') as f:f.write(json.dumps(a)+'\n')
            t=time.monotonic();diff.clear();first=time.time()
if __name__=='__main__':main()
