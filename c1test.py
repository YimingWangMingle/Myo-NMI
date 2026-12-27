"""Sealed C1 evaluation. Prepare on both hosts and compare lock hashes before run."""
import argparse, os, json, fcntl, time
from pathlib import Path
from functools import lru_cache
import numpy as np
import p0
from p0r_auto import get,sha,dump,iso
from p0r_conf import starts
from c1signal import ALL,FATIGUE
from c1prepare import R,S,N,commit_protocol
from walker import KIT,capacity

SRC=Path(__file__).resolve().parent
LOCK=R/'c1.lock'
OUT=R/'final'
FILES=dict(passive=None,normal='revised',fatpass=None,fatnom='nominal',oldctx='old-context',
           fixed='revised',swapped='revised',revised='revised')

def path_for(mode):
    key=FILES[mode]
    return None if not key else S/(key+'.npz')
def prepare():
    commit_protocol()
    bank=starts('c1test')
    meta=get(bank.with_suffix('.json'))
    assert meta['digest']==sha(bank)
    with np.load(bank) as z:
        sources=z['source'].astype(int).tolist()
        assert set(z['split'])=={'c1test'} and len(set(sources))==len(sources)==30
        assert meta['sources']==sources and not set(sources).intersection(meta['excluded'])
        assert (np.bincount((z['fraction']*6).astype(int))==5).all()
    choice=get(S/'decision.json')
    assert sha(S/'revised.npz')==choice['npz'] and sha(S/'revised.pt')==choice['pt']
    assert get(S/'human.json')['sha']==choice['human']==sha(S/'human.npz')
    assert choice['qualified']==get(S/'human.json')['qualified']
    split={h:[i for i in range(30) if ('B' if i%3==2 else 'A')==h] for h in 'AB'}
    files=['walker.py','p0.py','interval.cc','p0r_conf.py','c1signal.py','c1test.py',
           'c1prepare.py','C1_PROTOCOL.md','train.py','rollouts.py','c1train.py','c1score.py']
    plan=dict(human=choice['human'],selection=sha(S/'decision.json'),speed=1.25,bank=sha(bank),sources=sources,
        code={f:sha(SRC/f) for f in files},helpers={n:sha(KIT/'tools'/n) for n in
        ['pilot.py','human.py','hippo_probe.py','starts.py','paired_probe.py']},
        policies={m:sha(path_for(m)) if FILES[m] else None for m in ALL},
        modes=list(ALL),split=split,seeds=dict(bank=271201,bootstrap=5601))
    if LOCK.exists():assert get(LOCK)==plan
    else:
        assert not OUT.exists()
        dump(LOCK,plan)
    print('prepared',sha(LOCK),flush=True)
    return plan

@lru_cache(None)
def frozen():
    assert sha(LOCK)==os.environ['C1_LOCK']
    return get(LOCK)
def authorize(sig,path):
    d=frozen(); i=sig['index']; mode=sig['mode']
    assert i in d['split'][p0.HOST] and mode in d['modes']
    assert sig['human']==d['human'] and sig['policy']==d['policies'][mode]
    assert sig['speed_input']==d['speed'] and path.parent.resolve()==OUT.resolve()
    sig.update(lock=os.environ['C1_LOCK'],bank=d['bank'])

def recover(plan):
    # Quarantine an interrupted attempt only when no finished result exists.
    for path in OUT.glob('*/started'):
        d=path.parent
        if (d/'ok').exists():continue
        sig=get(path)
        authorize(sig,d)
        assert sig['lock']==sha(LOCK) and d.name==f"{sig['mode']}-{sig['index']:02d}"
        if (d/'metrics.json').exists():
            row=get(d/'metrics.json')
            assert all(row[k]==v for k,v in sig.items())
            assert sha(d/'trace.npz')==row['trace_sha']
            (d/'ok').write_text(sha(d/'metrics.json'))
        else:
            dest=R/'interrupted'/(d.name+'-'+str(time.time_ns()))
            dest.parent.mkdir(exist_ok=True)
            d.rename(dest)
def audit(index,rows):
    assert set(rows)==set(ALL) and len(rows)==8
    assert len({v['start_sha'] for v in rows.values()})==1
    assert len({v['source'] for v in rows.values()})==1
    assert all(x['source']==frozen()['sources'][index] for x in rows.values())
    for mode,row in rows.items():
        folder=OUT/f'{mode}-{index:02d}'
        assert row['resets']==1 and row['lock']==sha(LOCK)
        assert sha(folder/'trace.npz')==row['trace_sha']
    # All four executions share the same policy and start. They must be
    # numerically identical before capacity changes at 20 seconds.
    group=('revised','fixed','swapped','normal')
    signals=[]
    for m in group:
        with np.load(OUT/f'{m}-{index:02d}'/'trace.npz') as z:
            signals.append((z['cmd'][:1001],z['pose'][:1002],z['capacity'][:1001]))
    for x in signals[1:]:
        for u,v in zip(signals[0],x):np.testing.assert_array_equal(u,v)
    # Fatigue schedule equality on every overlapping control interval, including falls.
    with np.load(OUT/f'revised-{index:02d}'/'trace.npz') as z:cap=z['capacity']
    for m in FATIGUE:
        with np.load(OUT/f'{m}-{index:02d}'/'trace.npz') as z:
            q=z['capacity'];end=min(len(q),len(cap))
            np.testing.assert_array_equal(q[:end],cap[:end])
    return dict(index=index,early_equal=True,physical_equal=True)
def run(expected):
    plan=prepare()
    assert expected==sha(LOCK)
    os.environ['C1_LOCK']=expected
    guard=(R/'test.running').open('a')
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    OUT.mkdir(exist_ok=True)
    recover(plan)
    begin=time.monotonic()
    rows=p0.batch('c1test',plan['split'][p0.HOST],list(ALL),OUT,S/'human.npz',
                  {m:path_for(m) for m in ALL},workers=N,save=True)
    assert len(rows)==len(plan['split'][p0.HOST])*len(ALL)
    checks=[audit(i,{r['mode']:r for r in rows if r['index']==i}) for i in plan['split'][p0.HOST]]
    dump(R/'verified.json',dict(at=iso(),elapsed=time.monotonic()-begin,checks=checks,
         lock=expected,summary=sha(OUT/'summary.json'),host=p0.HOST,episodes=len(rows)))
    print('verified',iso(),p0.HOST,len(rows),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['prepare','run'])
    p.add_argument('--lock')
    args=p.parse_args()
    if args.action=='prepare':prepare()
    else:run(args.lock)

