"""Private Mac relay. No server-to-server credentials, simulation, selection or analysis."""
from pathlib import Path
import os,time,subprocess as sp,json,sys,shlex,shutil,concurrent.futures,fcntl
os.umask(0o077)
os.chdir(Path(__file__).resolve().parents[1])
links=json.load(open('ops/links.json'))
def ssh(h,cmd):
    r=sp.run(links[h]+[f'cd h2 && export H={h} && '+cmd],text=True,capture_output=True,timeout=140)
    if r.returncode:raise RuntimeError((h,r.returncode,r.stderr[-200:]))
    return r.stdout.strip()
def backup(h):
    d=Path('Archive')/h
    d.mkdir(exist_ok=True,parents=True)
    if shutil.disk_usage(d).free < 2600*1024**2:raise OSError('Mac storage reserve')
    x=links[h]
    r=sp.run(['rsync','-a','--partial','--timeout=220','--exclude=*.part','--exclude=lock','-e',shlex.join(x[:-1]),x[-1]+':h2/archive/',str(d)+'/'],timeout=1800)
    if r.returncode:raise RuntimeError(('rsync',h,r.returncode))
    print(time.ctime(),h,len(list(d.glob('*.tar'))),sum(p.stat().st_size for p in d.glob('*.tar')),flush=True)
def handover(idle,other):
    ticket=Path('ops/lease'+idle)
    if ticket.exists():j=int(ticket.read_text())
    else:
        j=int(ssh(other,'bash src/h2.sh lease '+idle))
        if j<0:return False
        ticket.write_text(str(j))
    ssh(idle,f'bash src/h2.sh receive {j}')
    ticket.unlink()
    print('leased',j,other,'to',idle,flush=True)
    return True
def relay():
    idle={h:ssh(h,'if tmux has-session -t h2-start 2>/dev/null || tmux has-session -t h2-extra 2>/dev/null || tmux has-session -t h2-resume 2>/dev/null; then echo busy; elif test -f results/idle; then echo idle; else echo check; fi') for h in 'AB'}
    if 'check' in idle.values(): print(time.ctime(),'check',idle,flush=True)
    if list(idle.values()).count('idle')!=1:return
    h=next(h for h in 'AB' if idle[h]=='idle')
    other='B' if h=='A' else 'A'
    stolen=0
    for _ in range(2):
        if handover(h,other):stolen+=1
        else:break
    if stolen:ssh(h,'bash src/h2.sh extra background')
if __name__=='__main__':
    with open('ops/relay.lock','a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            pending={}
            while not Path('ops/end').exists():
                try:
                    relay()
                    for h in 'AB':
                        if h in pending:
                            if not pending[h].done(): continue
                            pending.pop(h).result()
                        pending[h]=pool.submit(backup,h)
                except Exception as e:print(time.ctime(),str(e)[:190],flush=True)
                if 'once' in sys.argv:break
                time.sleep(240)

