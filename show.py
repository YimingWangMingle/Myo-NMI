"""Materialize the six locked development trials. Reuse any matching stored trajectory."""
from p0 import *
import shutil


def main():
    import sys
    base=Path(sys.argv[1])
    out=RUN/'show'
    out.mkdir(exist_ok=True)
    with (base/'lock.json').open() as f: lock=json.load(f)
    human=base/'human.npz'
    pi=devices(base)
    groups=MODES[:3] if HOST=='A' else ['context']
    jobs=[];rows=[]
    for m in groups:
        for i in range(6):
            d=f'{m}-{i:02d}'
            q=RUN/'active'/d
            r=json.loads((q/'metrics.json').read_text())
            if r['human']==digest(human) and (m not in pi or r['policy']==digest(pi[m])):
                assert r['trace_sha']==digest(q/'trace.npz')
                if not (out/d).exists(): shutil.copytree(q,out/d)
                rows.append(r)
            else:
                jobs.append(('dev',i,m,out,human,pi.get(m),lock['input_speed'],True))
    if jobs:
        init()
        with mp.get_context('fork').Pool(6) as pool:rows+=pool.map(episode,jobs,chunksize=1)
    write(out/'summary.json',rows)
    print('show',len(rows),len(jobs),'new')


if __name__=='__main__':main()

