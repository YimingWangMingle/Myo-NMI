"""Compare C1 checkpoints on development data. No test reads."""
from pathlib import Path
import json,sys,os,hashlib,shutil
from c1signal import BASE,STAGE
from c1score import read,digest,pairs,summary

def propose(base):
    root=base/'Results'
    passive=read(root/'A/results/calibration/summary.json')
    human=read(base/'seed/human.json')
    pool=[]
    for h in 'AB':
        t=root/h/'results/train'
        complete=sorted(t.glob('finished-*.json'))
        assert 3<=len(complete)<=6
        for j,p in enumerate(complete,1):
            assert p.name=='finished-%d.json'%j
            st=BASE+j*STAGE
            ck=t/f'{st:08d}.npz'
            meta=read(p)
            assert meta['npz']==digest(ck) and meta['pt']==digest(ck.with_suffix('.pt'))
            dev=[read(q) for q in sorted((t/f'dev{st:08d}').glob('revised-*/metrics.json'))]
            assert len(dev)==6 and [r['index'] for r in dev]==list(range(6))
            assert all(r['policy']==meta['npz'] and r['human']==human['sha'] and r['split']=='dev' for r in dev)
            obj=summary(dev)
            assert meta['summary']['passed']==obj['passed']
            vs=pairs(dev,passive)
            # Higher is better. Break exact ties with eligible paired burden, then step.
            gain=vs['mean_pct'] if vs['mean_pct'] is not None else -10000.
            drift=obj['mean_y'] if obj['mean_y'] is not None else 10000.
            rank=[int(obj['hard']==0),obj['passed'],obj['completed'],-drift,gain,-st]
            pool.append(dict(host=h,stage=j,step=st,summary=obj,rank=rank,
                             gain=vs['mean_pct'],eligible=vs['valid'],pt=meta['pt'],npz=meta['npz']))
    result=max(pool,key=lambda x:x['rank'])
    return dict(**result,human=human['sha'],qualified=human['qualified'],candidates=pool)

def choose(base):
    choice=propose(base)
    for rec in choice['candidates']:
        print(rec['host'],rec['step'],rec['rank'][:3],round(-rec['rank'][3],3))
    print('chosen',choice['host'],choice['step'])
    f=base/'seed/decision.json'
    if f.exists():assert read(f)==choice
    f.write_text(json.dumps(choice,allow_nan=False,sort_keys=True,indent=2)+'\n')
    for ext in ('pt','npz'):
        src=base/'Results'/choice['host']/f"results/train/{choice['step']:08d}.{ext}"
        assert choice[ext]==digest(src)
        shutil.copy2(src,base/'seed'/('revised.'+ext))
def evaluate(phase):
    import p0
    from c1prepare import N,S,R
    from c1test import path_for
    if phase=='calibration':
        modes=['fatpass']
    else:
        modes=['fixed','swapped','normal','oldctx','fatnom']
        if phase=='controls':modes=modes[:3]
        if phase=='references':modes=modes[3:]
    rows=p0.batch('dev',range(6),modes,R/phase,S/'human.npz',
                  {m:path_for(m) for m in modes},workers=N,save='screen')
    for m in modes:
        s=summary([r for r in rows if r['mode']==m])
        print(m,s['completed'],s['passed'],s['median_y'],flush=True)
if __name__=='__main__':
    if sys.argv[1]=='select':choose(Path.cwd())
    else:
        assert sys.argv[1] in ('calibration','controls','references','all-dev')
        evaluate(sys.argv[1])

