"""Measure slip between scheduled excitation knots and measured heel strikes. Never adjust the evaluator's alignment."""
from host_gate import require_worker
require_worker()
from repeated_exchange import *
def phase_error(hits,p):
    first=round(.24*p)
    t,j=np.nonzero(hits)
    slip=t+first-p*.5*np.arange(1,len(t)+1)
    return t,j,slip
def trace_features(x,p,r):
    assert p in range(46,79) and r['size']==round(2.08*p)
    g,q,_,hits=fields(x,r);t,j,slip=phase_error(hits,p)
    result=dict(hits=t,legs=j,lag=slip)
    if len(t)<2 or np.any(np.diff(j)==0):return dict(result,ok=False)
    a=check_events(x,dict(r,ok=True))
    if not a['valid'] or not r['ok']:return dict(result,ok=False)
    m=np.asarray(a['cycles'])
    if len(set(m[:,0]))<2:return dict(result,ok=False)
    return dict(result,ok=True,knee=m[:,3].max(),vertical=m[:,4].max(),speed=(x[-1,8]-x[0,8])*HZ/(len(x)-1),
       first=g[t,j],heel_force=g[t,j].mean())
def history(tag):
    admit();assert tag in STAGES
    root=Path('logs','repeat-'+tag)
    memo=read(root/'summary.json')
    assert memo['tag']==tag and memo['split']=='train' and memo['source']==sha('src/repeated_exchange.py')
    assert memo['parent']==sha(Path('servers',tag[6],'output/candidates',tag,'latest.npz'))
    assert not memo['teacher'] and not memo['ppo'] and len(memo['checks'])==7
    plans=[];l=[]
    for row in memo['checks']:
        if not row['available']:continue
        i=row['i'];items=[]
        for a in row['measures'][:2]:
            f=root/('release-%02d'%i)/(a['name']+'.npz')
            r=read(f.with_suffix('.json'))
            assert r['split']=='train' and r['parent']==memo['parent'] and sha(f)==a['trace']==r['archive']
            with np.load(f) as z:
                y=z['x'];n=len(z['delta']);assert n==r['size'] and arr(y)==a['trajectory']
            p=round(n/2.08);assert n==round(2.08*p)
            if len(y)<n:items.append(dict(ok=False));continue
            response=trace_features(y[:n],p,dict(r,ok=not r['fall'] and r['gap']>=-1.e-8))
            items.append(response)
        plans.append(dict(i=i,period=p,base=items[0],applied=items[1]))
        if all(t['ok'] and len(t['hits'])==4 for t in items):l.append(np.stack([v['lag'] for v in items]))
        print(tag,i,p,[(q['lag'].round(1).tolist(),round(q['knee'],3),round(q['vertical'],4)) if q['ok'] else None for q in items])
    m=np.median(np.abs(l),0) if l else None
    print('four strikes',len(l),'median absolute offset (ms)',None if m is None else m*20.)
    new=dict(code=sha(__file__),tag=tag,parent=sha(root/'summary.json'),split='train',ppo=False,extra_steps=0,paired=len(l),lag=m,plans=plans)
    target=Path('logs','clock-'+tag+'.json')
    if target.exists():assert read(target)==json.loads(jsonstr(new))
    else:put(target,new)
if __name__=='__main__':history(sys.argv[1])
