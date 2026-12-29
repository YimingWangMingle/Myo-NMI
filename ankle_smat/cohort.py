"""Preregister an entire disjoint cohort; never replace any of the 24 original outcomes."""
from trials import *
from resources import lease,capacity
from types import SimpleNamespace
import multiprocessing as mp
OUT=ROOT/'reference/starts'
RULE=dict(version='clean-dev-v1',reason='original three q(0) outside joint bounds before first action',
          retain_all_original=True,source=[3100,3550],exclude=['train','wide','challenge'],seed=764125,
          phase_bins=6,per_phase=4,generator='fc0077fb473bd83fffbb79412832dc5222129773e5d814881ce013a8e51e8da9',
          rule='fixed random order, first full historical stride only, valid compiled q0 ankle range both sides, no candidate outcome query',
          exclude_by_candidate=False,formal_access=False)

def generate():
    lease(300);preflight()
    src=Path.home()/'h2/src'
    sys.path.insert(0,str(src))
    import starts_bank as gen
    human=Path.home()/'c2/seed/generator.npz'
    assert sha(human)==RULE['generator']
    h,an=host()
    m=an.assemble(h.exosuit.read_config(),False)
    lo,hi=m.joint('ankle_angle_r').range
    joints=[m.joint('ankle_angle_'+s).id for s in 'rl']
    subset=1+h.HUMAN[joints]
    s=set()
    for key in RULE['exclude']:s.update(bank(key)['source'].tolist())
    order=[int(k) for k in np.random.default_rng(RULE['seed']).permutation(np.arange(*RULE['source'])) if k not in s]
    rule=dict(**RULE,order=order,hash=sha(src/'starts_bank.py'),bounds=[lo,hi])
    dst=OUT/'dev.npz'
    if (OUT/'rule.json').exists():assert read(OUT/'rule.json')==rule
    put(OUT/'rule.json',rule)
    if dst.exists():
        assert sha(dst)==read(OUT/'cohort.json')['sha256']
        return
    opt=SimpleNamespace(split='dev',human=human,input_speed=1.25,align=False,seconds=9)
    gen.initialize(opt)
    n=capacity()['workers'];bins=[0]*6;rows=[];audit=[]
    with mp.get_context('fork').Pool(n) as pool:
        for a in range(0,len(order),n):
            lease(180)
            for cyc,record in pool.map(gen.collect,order[a:a+n]):
                audit.append(record)
                if not cyc:record['reason']='no stride';continue
                item=cyc[0];q=item['state'][subset]
                j=int(item['fraction']*6)
                if not np.isfinite(q).all() or q.min()<lo or q.max()>hi:record['reason']='q0 out of range';continue
                if bins[j]>=4:record['reason']='bin filled';continue
                record['reason']='included';bins[j]+=1;rows.append(item)
            if len(rows)==24:break
    put(OUT/'audit.json',audit)
    assert bins==[4]*6 and not s.intersection({x['source'] for x in rows})
    gen.write(dst,rows,opt)
    z=clean_bank(check=False)
    put(OUT/'cohort.json',dict(rule=sha(OUT/'rule.json'),sha256=sha(dst),bins=bins,attempts=len(audit),
         source=z['source'],short=[int(np.flatnonzero((z['fraction']*6).astype(int)==i)[0]) for i in range(6)]))
    print('audit records',len(audit),bins,sha(dst))

def clean_bank(check=True):
    p=OUT/'dev.npz'
    if check:
        f=read(OUT/'cohort.json')
        assert sha(p)==f['sha256'] and sha(OUT/'rule.json')==f['rule']
    with np.load(p,allow_pickle=False) as a:
        assert set(a['split'])=={'dev'} and str(a['human_sha'])==RULE['generator']
        z={k:a[k] for k in ('state','obs','source','phase','fraction','tick')}
        seg={arr(x) for x in a['stride_states']}
    assert np.bincount((z['fraction']*6).astype(int)).tolist()==[4]*6
    assert len(set(z['source']))==len({arr(x) for x in z['state']})==24
    for b in RULE['exclude']:
        with np.load(SEED/(b+'.npz'),allow_pickle=False) as w:
            assert not set(z['source']).intersection(w['source'])
            assert not seg.intersection({arr(x) for x in w['stride_states']})
    return z

if __name__=='__main__':
    with lock(ROOT/'ops/locks/cohort'):generate()
