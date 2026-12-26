"""Increase representation of short-lived support patterns using only the training range."""
from p0r_trial import *
from types import SimpleNamespace
import starts_bank as bank
import multiprocessing as mp
def draw(i):
    gate()
    return bank.collect(i)
def build():
    if host!='A' or not allow(480,True):return
    out=r/'outbox'/'support.npz'
    if out.exists() or (r/'support.attempt').exists():return
    dump(r/'support.attempt',iso(),True)
    used=set()
    for name in ('train','dev','heldout','wide','blind'):
        with np.load(starts(name)) as z:used.update(map(int,z['source']))
    w=bank.Walker()
    seed=61091
    choices=[int(i) for i in np.random.default_rng(seed).permutation(np.arange(*bank.BOUNDS['train'])) if int(i) not in used]
    opt=SimpleNamespace(input_speed=1.25,human=p0.D/'models/human.npz',align=False,seconds=9)
    bank.initialize(opt)
    need=[80,24,24];groups=[[],[],[]];audit=[]
    rules=dict(at=iso(),seed=seed,bounds=bank.BOUNDS['train'],used=sorted(used),order=choices,slots=need,
               strata=['unrestricted','cycle bin 6, left only','cycle bin 5, double support'],generator=sha(BASE/'starts_bank.py'))
    dump(r/'starts'/'support.rules',rules)
    with mp.get_context('fork').Pool(8) as pool:
        for j in range(0,360,8):
            gate(30,True)
            for rows,a in pool.map(draw,choices[j:j+8]):
                audit.append(a)
                if not rows:continue
                taken=False
                for row in rows:
                    q=int(row['fraction']*8)
                    if q not in (5,6):continue
                    w.reset(state=row['state'],history=row['history'])
                    feet=tuple(int(f) for f in w.feet())
                    k=1 if q==6 and feet==(0,1) else 2 if q==5 and feet==(1,1) else 0
                    if k and len(groups[k])<need[k]:
                        groups[k].append(row);taken=True;break
                if not taken and len(groups[0])<need[0]:groups[0].append(rows[0])
            if list(map(len,groups))==need:break
    allrows=sum(groups,[])
    assert len(allrows)==len(set(int(v['source']) for v in allrows)) and len(allrows)>=90
    assert not used.intersection(int(v['source']) for v in allrows)
    arrays={k:np.stack([v[k] for v in allrows]) for k in allrows[0] if k!='trace'}
    arrays['split']=np.array(['train']*len(allrows))
    tmp=r/'starts'/'support.pending.npz'
    np.savez_compressed(tmp,**arrays)
    dump(r/'starts/support.json',dict(at=iso(),counts=list(map(len,groups)),ids=arrays['source'].tolist(),audit=audit,sha=sha(tmp)))
    tmp.replace(out)
    print('additional train sources',list(map(len,groups)),sha(out),flush=True)
def train(file):
    from p0r_late import late_args
    gate(45,True)
    c=get(file)
    assert sha(Path(__file__))==c['support_code']
    a=late_args(file)
    bank=r/('outbox' if host=='A' else 'inbox')/'support.npz'
    assert sha(bank)==c['support_sha']
    a[a.index('--bank')+1]=str(bank)
    dump(file.parent/'support-args.json',a)
    os.environ['P0R_CONFIG']=str(file)
    os.execv(sys.executable,[sys.executable,str(BASE/'train.py')]+a)
if __name__=='__main__':
    if len(sys.argv)>1:train(Path(sys.argv[1]).resolve())
    else:build()

