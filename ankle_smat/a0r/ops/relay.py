import os,sys,subprocess,shlex,pathlib,json,time,hashlib,concurrent.futures
from pathlib import Path as F
os.umask(0o077)
here=F(__file__).resolve().parents[1];os.chdir(here)
old=here.parents[1]/'ankle_smat/ankle-v1.1'
links=json.loads((old/'ops/links.json').read_text())
stop=json.loads((old/'ops/lease.json').read_text())['stop']
remote='private/A0-R/'+here.name
def execute(h,cmd):
    for j in range(4):
        a=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=2700)
        msg=a.stdout.decode(errors='replace')
        for row in links.values():msg=msg.replace(row[-1],'[server]').replace(row[-1].split('@')[-1],'[host]')
        if not a.returncode:return msg
        if a.returncode not in (255,12,30,23):break
        time.sleep(2**j)
    raise RuntimeError(h+' '+msg[-950:])
def sh(h,code):
    return execute(h,links[h]+['bash -c '+shlex.quote('set -eu; umask 077; cd "$HOME"/'+remote+'; export H='+h+' PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONUNBUFFERED=1 LP_NUM_THREADS=1; export PATH="$HOME/p0cpu/venv/bin:$PATH"; '+code)])
def copy(h,paths,down=False):
    target=links[h][-1]+':'+remote+'/'
    prefix=['rsync','-rltR','--partial','--exclude=.DS_Store','--exclude=.git','--exclude=__pycache__','--exclude=*.part','--exclude=._*','-e',shlex.join(links[h][:-1])]
    for x in paths:assert not F(x).is_absolute() and '..' not in F(x).parts and x.split('/')[0] in ('inputs','legacy','reference','src','runtime','out','protocol.yaml','lock.json','plan.json','logs','video_jobs','work','snapshots')
    if down:
        dst=here/'servers'/h;dst.mkdir(exist_ok=True,parents=True)
        return execute(h,prefix+[target+x for x in paths]+[str(dst)+'/']) if len(paths)==1 else ''.join(copy(h,[x],True) for x in paths)
    return execute(h,prefix+paths+[target])
def both(f,roles='AB'):
    with concurrent.futures.ThreadPoolExecutor(len(roles)) as pool:
        work={h:pool.submit(f,h) for h in roles};return {h:t.result() for h,t in work.items()}
def live():
    if time.time()+2400>=stop:raise RuntimeError('lease')
    for h,s in both(lambda h:sh(h,'test -f ../../ankle_smat/ankle-v1.1/STOP; date +%s; df -Pk . | tail -1 | awk \'{print $4}\'')).items():
        t,k=map(int,s.split());assert abs(time.time()-t)<120 and k>8*1024**2
if __name__=='__main__':
    op,roles,*args=sys.argv[1:]
    if op!='get':live()
    def one(h):
        if op=='sh':return sh(h,args[0])
        return copy(h,args,op=='get')
    for h,v in both(one,roles).items(): print(h,v.strip())
