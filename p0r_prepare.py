"""Freeze by source, before path optimization. No candidate sees blind episodes."""
from p0r_auto import *
from types import SimpleNamespace
import numpy as np, multiprocessing as mp
import starts_bank as bank
from p0 import D,HOST,Walker
r=root()
def collect(i):
    gate()
    return bank.collect(i)
def main():
    kind,subset,n,seed=('wide','dev',24,26041) if HOST=='A' else ('blind','heldout',30,26042)
    dst=r/'starts'/(kind+'.npz')
    if dst.exists():
        assert sha(dst)==get(dst.with_suffix('.json'))['digest'];return
    old=set()
    for k in ('train','dev','heldout'):
        with np.load(D/'starts'/(k+'.npz')) as a:old.update(map(int,a['source']))
    # Reserve also the original generator's first 128 source attempts.
    bound=bank.BOUNDS[subset]
    old.update(map(int,np.random.default_rng(5601).permutation(np.arange(*bound))[:128]))
    frames=[int(i) for i in np.random.default_rng(seed).permutation(np.arange(*bound)) if i not in old]
    opt=SimpleNamespace(split=kind,input_speed=1.25,human=D/'models/human.npz',align=False,seconds=9)
    rules=dict(seed=seed,subset=kind,bounds=bound,count=n,exclude=sorted(old),order=frames,
        generator=sha(BASE/'starts_bank.py'),human=sha(opt.human),rule='one first complete cycle per unused source, deterministic phase; six phase strata, sequential quotas')
    dump(dst.with_suffix('.rules'),rules)
    bank.initialize(opt)
    w=bank.w
    bins=[0]*6;rows=[];audit=[];feet=[]
    with mp.get_context('fork').Pool(8) as pool:
        for start in range(0,len(frames),8):
            gate(12,True)
            for cycles,check in pool.map(collect,frames[start:start+8]):
                audit.append(check)
                if not cycles:continue
                e=cycles[0]
                j=int(6*e['fraction'])
                if bins[j]>=n//6:continue
                w.reset(state=e['state'],history=e['history'])
                feet.append([int(a) for a in w.feet()])
                rows.append(e);bins[j]+=1
            if len(rows)==n:break
    assert len(set(e['source'] for e in rows))==len(rows)==n,(len(rows),bins)
    assert all(any(x) for x in zip(*feet))
    assert not old.intersection(e['source'] for e in rows)
    bank.write(dst,rows,opt)
    dump(dst.with_suffix('.json'),dict(digest=sha(dst),rules=sha(dst.with_suffix('.rules')),at=iso(),
            sources=[e['source'] for e in rows],contacts=feet,bins=bins,audit=audit))
    print(kind,n,bins,np.array(feet).sum(0),sha(dst))
if __name__=='__main__':main()

