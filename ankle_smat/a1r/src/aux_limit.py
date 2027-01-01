"""Limit the separate diagnostic during full-width sampling. The trainer is never signalled or modified."""
from host_gate import require_worker
import json,time,fcntl,os
from pathlib import Path as P
h=require_worker()
root=P.cwd().resolve()
def read(p):return json.loads(P(p).read_text())
def processes():
    for p in P('/proc').glob('[0-9]*'):
        try:
            if (p/'cwd').resolve()!=root:continue
            cmd=(p/'cmdline').read_bytes().split(b'\0')
            if cmd[1:5]!=[b'-u',b'-B',b'src/joint_response.py',b'--fresh' if h=='A' else b'--resume']:continue
            if os.sched_getscheduler(int(p.name))==os.SCHED_IDLE:yield int(p.name)
        except (OSError,PermissionError):continue
def main():
    cpus=set(read('logs/preflight.json')['capacity']['permitted'])
    assert cpus==os.sched_getaffinity(0)
    with open('work/joint-priority.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        previous=None
        while True:
            require_worker(h)
            ids=list(processes())
            if not ids:return
            info=read('logs/observer.json')
            # No core is reserved. All eight remain available to the current main search.
            mask={min(cpus)} if info['job']=='search' or info['foreground']>.73 else cpus
            if mask!=previous:
                print(int(time.time()),h,info['job'],len(ids),'idle diagnostic CPUs',sorted(mask),flush=True)
                previous=mask
            for pid in ids:
                try:
                    if (P('/proc')/str(pid)/'cwd').resolve()!=root:continue
                    if pid in processes() and os.sched_getaffinity(pid)!=mask:os.sched_setaffinity(pid,mask)
                except ProcessLookupError:pass
            time.sleep(30)
if __name__=='__main__':main()
