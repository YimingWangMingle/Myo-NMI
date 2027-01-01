"""Compare the two errors on the same successful training starts before and after each proposed change."""
from host_gate import require_worker
require_worker()
from basis import *
from tangent_fit import good
KIN=[1,3]
def agreement(a,b):
    assert len(a['all'])==len(b['all']) in (14,18)
    keep=[];missing=[];new=[]
    for j,(r,s) in enumerate(zip(a['all'],b['all'],strict=True)):
        assert r['split']==s['split']=='train' and r['hash']==s['hash'] and r['i']==s['i'] and r['limit']==s['limit']
        if j>=10:continue
        if good(r) and good(s):keep.append([np.array(t['err'])[KIN] for t in (r,s)])
        elif good(r):missing.append(r['i'])
        elif good(s):new.append(s['i'])
    assert len(keep)+len(missing)==a['safe'] and len(keep)+len(new)==b['safe']
    ok=all(b[k]>=a[k] for k in ('eligible','safe','recovery')) and b['hard']<=a['hard']
    attrs=dict(safe=ok,paired=len(keep),lost=missing,added=new)
    if not keep:return dict(attrs,eligible=False)
    x=np.asarray(keep)
    assert x.ndim==3 and x.shape[1:]==(2,2) and np.isfinite(x).all()
    ref,trial=np.median(x,axis=0)
    paired_change=np.median(x[:,1]-x[:,0],axis=0)
    unpaired_change=(np.array(b['median'])-a['median'])[KIN]
    margin=np.maximum.reduce([trial-ref,paired_change,unpaired_change])
    gains=-margin/np.array(P['tol'])[KIN]
    passed=bool(ok and len(keep)>=max(5,a['safe']-1) and min(gains)>=0)
    return dict(attrs,eligible=passed,before=ref,after=trial,paired_change=paired_change,unpaired_change=unpaired_change,
                gains=gains,paired_both=int(np.sum((x[:,1]<x[:,0]).all(1))))
def select(reports):
    # Ties prefer the unmodified parent. This selector acts only on training rows.
    a=reports[0];ranks=[(0.,0)]
    for j,b in enumerate(reports[1:],1):
        r=agreement(a,b)
        if not r['eligible']:continue
        g=r['gains'];ranks.append((float(np.min(g)+.12*np.sum(g)),j))
    return max(ranks,key=lambda r:r[0])[1]
def audit(tags):
    require_worker('B')
    assert os.sched_getscheduler(0)==os.SCHED_IDLE and valid()==sha('inputs.lock.json')
    rows=[]
    for name in tags:
        assert name.startswith('cycle-') and name[6] in 'AB' and name[8:].isdigit()
        h=name[6];p=Path('servers',h,'output/candidates',name)
        source=p/'search/summary.json';stamp=read(f'logs/{h}-candidates-{name}-sync.json')
        assert stamp['verified'] and stamp['files']['search/summary.json']==sha(source)
        r=read(source);assert not r['ppo'] and r['spec']['split']=='train' and r['spec']['mode']=='bare'
        assert len(r['checked'])==18 and not set(r['checked'])&set(r['probe'])
        values=r['validation'];checks=[]
        assert len(values)==13
        for i,b in enumerate(values):
            assert r['checked']==[q['i'] for q in b['all']] and all(q['split']=='train' and arr(bank('train')['state'][q['i']])==q['hash'] for q in b['all'])
            pair=agreement(values[0],b);checks.append(pair)
            if i:print(name,i,pair['paired'],int(pair['safe']),int(pair['eligible']),np.round(pair.get('gains',[0.,0.]),3),flush=True)
        rows.append(dict(tag=name,source=sha(source),chosen=r['selected'],matched=select(values),pairs=checks))
    print('results')
    for s in rows:
        z=s['pairs'][s['chosen']];print(s['tag'],s['chosen'],s['matched'],z['paired'],z['lost'],z['added'],np.round(z.get('gains',[0.,0.]),3))
    return rows
if __name__=='__main__':
    rows=audit(sys.argv[1:])
    if rows:
        p=Path('logs',f"matched-progress-{rows[0]['tag']}-{rows[-1]['tag']}.json")
        packet=dict(source=sha(__file__),origins=rows,training=True,mode='bare',additional_substeps=0)
        if p.is_file():assert p.read_text()==jsonstr(packet)
        else:put(p,packet)
