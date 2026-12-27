"""Independent, phase-stratified C1 holdout and passive-only checkpoint calibration."""
import os, sys, json, multiprocessing as mp
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import p0, starts_bank as bank
from p0r_auto import dump, get, sha
from p0r_conf import summarize, starts
from walker import actor

R=p0.RUN
S=R.parent/'seed'
N=int(os.environ['C1_CPUS'])
PROTOCOL=Path(__file__).with_name('C1_PROTOCOL.md')
def commit_protocol():
    f=R/'protocol.sha256'
    if not f.exists():dump(f,sha(PROTOCOL),True)
    assert f.read_text()==sha(PROTOCOL)
def reserve():
    dst=R/'starts'/'c1test.npz'
    if dst.exists():
        assert sha(dst)==get(dst.with_suffix('.json'))['digest']
        return
    old=set()
    for name in ['train','dev','heldout','wide','blind']:
        with np.load(starts(name)) as z:old.update(map(int,z['source']))
    bound=bank.BOUNDS['heldout']
    old.update(map(int,np.random.default_rng(5601).permutation(np.arange(*bound))[:128]))
    frames=[int(i) for i in np.random.default_rng(271201).permutation(np.arange(*bound)) if i not in old]
    opt=SimpleNamespace(split='c1test',input_speed=1.25,human=p0.D/'models/human.npz',align=False,seconds=9)
    bank.initialize(opt)
    bins=[0]*6;rows=[];audit=[]
    with mp.get_context('fork').Pool(N) as pool:
        for start in range(0,len(frames),N):
            for cyc,checks in pool.map(bank.collect,frames[start:start+N]):
                audit.append(checks)
                if not cyc:continue
                v=cyc[0];j=int(6*v['fraction'])
                if bins[j]==5:continue
                rows.append(v);bins[j]+=1
            if len(rows)==30:break
    src=[i['source'] for i in rows]
    assert bins==[5]*6 and len(set(src))==30 and not set(src).intersection(old)
    bank.write(dst,rows,opt)
    dump(dst.with_suffix('.json'),dict(digest=sha(dst),sources=src,bins=bins,audit=audit,
                                      excluded=sorted(old),seed=271201,reference=sha(opt.human)))
    print('sealed',sha(dst),bins,flush=True)

# Interpolate only related checkpoints that share the same ordered neurons.
# Preserve the original state, measurement conventions and step dynamics.
recipes={'A':[('balanced',0.,1.65,.1),('balanced',.18,2.,.30),('champion',.14,1.35,.2)],
         'B':[('champion',0.,1.3,.25),('champion',.30,1.65,.3),('balanced',.1,1.3,.35)]}
def make(base,mix,gain,damp):
    a=list(actor(S/(base+'.npz')));b=list(actor(S/'stable.npz'))
    w=np.zeros_like(b[0]);w[:,:66]=a[0];w[:,65]*=gain
    w[:,66]=a[0][:,65]*damp
    a[0]=w
    weights=[((1-mix)*x+mix*y).astype(np.float32) for x,y in zip(a,b)]
    assert all(np.isfinite(v).all() for v in weights)
    return weights
def calibrate(specs,offset=0):
    for i,recipe in enumerate(specs,offset):
        assert i<6
        f=R/'passive'/(p0.HOST+str(i));f.mkdir(parents=True,exist_ok=True)
        h=f/'human.npz'
        weights=make(*recipe)
        if not h.exists():
            np.savez(h,**{'p%d'%k:x for k,x in enumerate(weights)})
        assert all(np.array_equal(x,y) for x,y in zip(weights,actor(h)))
        dump(f/'recipe.json',dict(recipe=recipe,sha=sha(h),inputs={n:sha(S/(n+'.npz')) for n in (recipe[0],'stable')}))
        rows=p0.batch('wide',list(range(24)),['passive'],f,h,{},workers=N,save='screen')
        report=summarize(rows)
        dump(f/'score.json',report)
        print(f.name,report,flush=True)
if __name__=='__main__':
    commit_protocol()
    if sys.argv[1]=='prepare':
        if p0.HOST=='A':reserve()
        calibrate(recipes[p0.HOST])
    else:calibrate(json.loads(sys.argv[1]),3)

