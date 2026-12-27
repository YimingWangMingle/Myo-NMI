"""Guarded reproduction of the initial model on unchanged primary development sources."""
from c2common import R,S,SRC,N,H,sha,get,dump,iso,actor,forward,Walker,p0,arrsha,readbank,path,KIT,mj,fingerprint
from p0r_conf import summarize,starts
import numpy as np, os, sys, inspect, shutil, platform, time
from pathlib import Path
def check():
    assert not os.getenv('P0R_ACTIVE') and os.getenv('H1_ACTIVE')=='1' and H in 'AB'
    phys=get(S/'physics.json')
    expect=get(SRC/'C2.json')['seed_files']
    for n in ('human.pt','human.npz'): assert sha(S/n)==expect[n]
    assert sha(path('train'))==get(path('train').with_suffix('.json'))['digest']
    assert sha(path('wide'))==expect['wide.npz']
    assert sha(SRC/'interval.cc')==phys['engine']
    assert all(sha(KIT/z)==d for z,d in phys['models'].items())
    assert all(sha(KIT/'tools'/(n+'.py'))==d for n,d in phys['interface'].items())
    assert sha(KIT/'reference_subset.npz')==phys['ref'] and sha(starts('dev'))==phys['starts']['dev']
    tr,wi=readbank(path('train')),readbank(path('wide'))
    assert len(set(tr['source']))==96 and len(set(wi['source']))==24 and not set(tr['source'])&set(wi['source'])
    assert set(tr['split'])=={'train'} and set(wi['split'])=={'wide'}
    w=Walker()
    assert w.m.na==26 and w.m.nu==28 and mj.__version__==phys['version']
    assert w.m.opt.timestep==1/1200 and arrsha(w.m.body_mass)==phys['body']
    assert arrsha(w.m.actuator_gainprm)==phys['gain'] and arrsha(w.m.jnt_range)==phys['joints']
    obs=inspect.getsource(w.h.observe)
    assert w.h.observe(w.d,1.25).shape==(65,)
    info=dict(seed=sha(S/'human.npz'),pt=sha(S/'human.pt'),train=sha(path('train')),wide=sha(path('wide')),
        physics=phys,source=obs,metric=sha(SRC/'p0.py'),scoring=sha(SRC/'p0r_conf.py'),walker=sha(SRC/'walker.py'),
        python=platform.python_version(),numpy=np.__version__)
    f=R/'inputs.json'
    if f.exists():assert get(f)==info
    else:dump(f,info)
    print('fingerprint',fingerprint(info),'cpus',N,'single-frame raw observation',obs.strip()[:240],flush=True)
def main():
    check()
    rows=p0.batch('wide',range(24),['passive'],R/'baseline',S/'human.npz',{},workers=N,save=True)
    summary=summarize(rows)
    dump(R/'baseline/score.json',summary)
    assert (summary['passed'],summary['falls'],summary['bad'])==(11,13,0)
    dump(R/'ready.json',dict(at=iso(),host=H,baseline=summary,inputs=sha(R/'inputs.json')))
    print('baseline',summary['passed'],summary['falls'],summary['bad'])
if __name__=='__main__':main()
