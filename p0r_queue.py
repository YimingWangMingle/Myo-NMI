"""The guard starts this dispatcher once. Only local, versioned stage manifests."""
import os,sys,time,subprocess as sp
from p0r_auto import root,allow,control,sha,dump,iso,get,BASE
r=root()
def main():
    prior=None
    if len(sys.argv)>2 and sys.argv[1]=='--prior':prior=sys.argv[2]
    for k in ('inbox','outbox','logs','starts','trials','eval','reports','stages'):
        (r/k).mkdir(exist_ok=True)
    dump(r/'metadata.json',dict(host=os.environ['H'],argv=sys.argv,at=iso(),guard=sha(BASE/'p0r_auto.py'),prior=prior))
    while allow():
        jobs=sorted(p for p in (r/'stages').glob('*.json') if not p.with_suffix('.done').exists())
        if not jobs or not allow(new=True):
            time.sleep(3);continue
        p=jobs[0];job=get(p)
        mod=job['script']
        assert mod in ('p0r_prepare.py','p0r_diag.py','p0r_study.py','p0r_smoke.py','p0r_evaluate.py','test_p0r.py','p0r_results.py')
        script=BASE/mod
        assert sha(script)==job['sha']
        if not allow(job.get('reserve',10),True):break
        args=[sys.executable,str(script),*job.get('args',[])]
        with (r/'logs'/p.stem).open('a') as log:
            print(iso(),args,file=log,flush=True)
            rc=sp.call(args,stdout=log,stderr=sp.STDOUT)
        dump(p.with_suffix('.done'),dict(rc=rc,at=iso(),sha=job['sha']))
        if rc:dump(r/'logs'/(p.stem+'.failed'),dict(code=rc,at=iso()))
        if not rc and job.get('finish'):break
if __name__=='__main__':main()

