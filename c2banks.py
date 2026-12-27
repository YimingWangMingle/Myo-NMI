"""Reserve first-cycle source-disjoint C2 banks. Do not evaluate any test candidate."""
from c2common import *
from types import SimpleNamespace
import starts_bank as bank
import multiprocessing as mp
def build(name,n):
    dst=path(name)
    if dst.exists():
        assert sha(dst)==get(dst.with_suffix('.json'))['digest']
        return
    subset='train' if name=='train' else ('dev' if name=='challenge' else 'test')
    banned=set(get(S/'c1test.json')['sources'])
    for k in ('train','dev','heldout','wide','blind'):
        with np.load(starts(k)) as z:banned.update(map(int,z['source']))
    if name=='test':
        banned.update(map(int,np.random.default_rng(5601).permutation(np.arange(*C['test']))[:128]))
    seed=C['bank_seeds'][name]
    ids=[int(i) for i in np.random.default_rng(seed).permutation(np.arange(*C[subset])) if i not in banned]
    opt=SimpleNamespace(split=name,input_speed=1.25,human=S/'generator.npz',align=False,seconds=9)
    rules=dict(order=ids,exclude=sorted(banned),seed=seed,total=n,rule='first complete eligible right stride per distinct source, first phase quota',
        initial=sha(opt.human),generator=sha(SRC/'starts_bank.py'),script=sha(Path(__file__)))
    lock(dst.with_suffix('.rules'),rules)
    bank.initialize(opt);bins=[0]*6;rows=[];audit=[]
    with mp.get_context('fork').Pool(N) as pool:
        for j in range(0,len(ids),N):
            budget(10)
            for cyc,check in pool.map(bank.collect,ids[j:j+N]):
                audit.append(check)
                if not cyc:continue
                e=cyc[0];k=int(e['fraction']*6)
                if bins[k]>=n//6:continue
                bins[k]+=1;rows.append(e)
            if len(rows)==n:break
    source=[int(e['source']) for e in rows]
    assert len(set(source))==len(rows) and not set(source)&banned
    if len(rows)<n:
        dump(dst.with_suffix('.short'),dict(audit=audit,bins=bins))
        if name=='test':return
        raise ValueError((name,bins,n))
    assert len(set(arrsha(e['state']) for e in rows))==n
    bank.write(dst,rows,opt)
    dump(dst.with_suffix('.json'),dict(at=iso(),sources=source,digest=sha(dst),rules=sha(dst.with_suffix('.rules')),
         bins=bins,attempts=len(audit),audit=audit))
    print(name,'sealed',len(rows),bins,len(audit),sha(dst),flush=True)
def cross():
    sources=set();states=set();segments=set()
    for n,f in [('train',path('train')),('wide',starts('wide')),('challenge',path('challenge')),('test',path('test'))]:
        if not f.exists() and n=='test':continue
        with np.load(f) as z:
            a=set(map(int,z['source']));q={arrsha(v) for v in z['state']}
            b={arrsha(v) for v in z['stride_states']}
            lo,hi=C['dev' if n in ('wide','challenge') else n]
            assert all(lo<=i<hi for i in a) and len(a)==len(z['source'])
            assert not (sources&a or states&q or segments&b)
            sources|=a;states|=q;segments|=b
    dump(R/'partition.json',dict(sources=len(sources),states=len(states),cross_stride_duplicates=0,
         generated_stride_states=len(segments),reference_frames_per_init=1,buffer=100))
def run():
    inputs()
    if H=='A':
        build('test',30);build('challenge',12)
        for label,modes,h in [('baseline',['passive','bare'],'human'),('legacy',['passive'],'generator')]:
            out=R/'diagnostics'/label
            records=p0.batch('wide',range(24),modes,out,S/(h+'.npz'),{},workers=N,save='screen')
            for m in modes:
                v=[r for r in records if r['mode']==m]
                print(label,m,sum(r['passed'] for r in v),sum(r['completed'] for r in v),flush=True)
    else:
        build('train',96)
if __name__=='__main__':
    if len(sys.argv)>1:cross()
    else:run()
