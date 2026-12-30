"""Two independent reductions. The original gate and gait.condition remain authoritative."""
from basis import *
import csv
def confirm(ok,msg):
    if not ok:raise ValueError(msg)
def independently(r):
    t=r['elapsed_s']
    x=(r['nsub']==108000 and abs(t-90)<=1e-6 and .81<=r['speed_m_s']<=.99 and abs(r['lateral_m'])<=1.
       and not r['fall'] and not r['hard_human'] and not r['hard_force'] and r['in_bounds'] and r['single_reset']
       and r['finite'] and r['alternating'] and r['both_5s'])
    confirm(bool(r['hard'])==bool(r['hard_human'] or r['hard_force']),'hard flags')
    confirm(bool(x)==bool(r['strict'])==(not gate(r)),'gate mismatch')
    confirm(list(gate(r))==r['errors'],'reasons')
    return x
def trajectory(r,path,model):
    confirm(sha(path)==r['archive'] and sha(model)==r['policy'],'archive or model mismatch')
    with np.load(path,allow_pickle=False) as z:
        for k,h in r['fields'].items():confirm(arr(z[k])==h,'altered '+k)
        confirm(not z['command_N'].any(),'nonzero input')
        w=weights(model);f=load()[1].actor
        if H!='Mac':
            for x,a in zip(z['obs'][:-1],z['action'][:-1],strict=True):confirm(np.array_equal(f(w,x),a),'actor changed')
        on,hit=events(z['vgrf_N'])
        confirm(np.array_equal(hit,z['hit']) and np.array_equal(on,z['on']),'contact')
        both,alt=rolling(hit,r['ticks']);confirm((both,alt)==(r['both_5s'],r['alternating']),'rolling contacts')
        if r['strict']:
            g=compare(z,r['mass_kg'])
            confirm(g is not None,'missing stride')
            x=np.asarray(r['gait']['per_side']);y=g['per_side']
            if H=='Mac':
                # Secondary Mac diagnostic only. All scoring uses untouched Linux values and tolerances.
                confirm(np.array_equal(x<=P['tol'],y<=P['tol']),'cross-platform classification')
                with open('logs/mac-numeric.jsonl','a') as f:f.write(json.dumps(dict(policy=r['policy'],cid=r['cid'],index=r['index'],delta=float(abs(x-y).max())))+'\n')
                confirm(np.max(abs(x-y))<=1.e-11,'Mac archive drift')
            else:confirm(np.array_equal(x,y),'inconsistent full stride data')
def group(rows,cid,digest):
    rows=sorted(rows,key=lambda r:r['index'])
    confirm([r['index'] for r in rows]==list(range(24)),'duplicate or missing start')
    confirm(len(set(r['init_hash'] for r in rows))==24,'duplicate state')
    tol=np.array(P['tol']);strict=[];values=[];invalid=[];full=[];hard=0;human=0;force=0;bad=0
    for r in rows:
        i=r['index'];confirm(r['split']=='dev' and r['limit']==90 and r['cid']==cid and r['mode']==C[cid] and r['policy']==digest and r['lock']==sha('inputs.lock.json'),'mixed experiment')
        confirm(r['source']==int(bank('dev')['source'][i]) and r['init_hash']==INITS[f'{cid}-{i}']['init_hash'],'initial mismatch')
        confirm(np.isfinite([r[k] for k in ('elapsed_s','speed_m_s','lateral_m','ankle_peak_deg')]).all(),'nonfinite')
        if r['complete']:full.append(i)
        hard+=int(r['hard']);human+=int(r['hard_human']);force+=int(r['hard_force'])
        bad+=int(not r['finite'] or not r['in_bounds'] or not r['single_reset'])
        passed=independently(r)
        if not passed:continue
        strict.append(i)
        g=r['gait']
        if g is None or len(g.get('strides',[]))!=2 or min(g['strides'])<1:invalid.append(i);continue
        a=np.asarray(g['per_side'])
        confirm(a.shape==(2,7) and np.isfinite(a).all() and (a>=0).all(),'sides invalid')
        v=np.maximum(*a);confirm(np.array_equal(g['worst'],v),'one side omitted')
        values.append(v)
    legacy=condition([dict(r,steady=r.get('gait') if r['index'] not in invalid else None) for r in rows])
    n=len(values);ratios=med=over=None;hits=0
    if n:
        a=np.sort(values,axis=0)
        med=(a[(n-1)//2]+a[n//2])/2
        ratios=med/tol;over=(a>tol).mean(axis=0);hits=int((med<=tol).sum())
        if not invalid:confirm(np.array_equal(legacy['median'],med) and np.array_equal(legacy['over'],over),'median mismatch')
    walk=len(strict)>=22 and hard==0 and bad==0
    natural=bool(n and not invalid and hits==7)
    confirm(legacy['strict']==len(strict) and legacy['gait']==natural and legacy['hard']==hard and (not bad or not walk),'legacy mismatch')
    return dict(n=24,cid=cid,mode=C[cid],policy=digest,strict=len(strict),strict_starts=strict,complete=len(full),falls=sum(r['fall'] for r in rows),early=[r['index'] for r in rows if r['first5']],
        failed={str(r['index']):r['errors'] for r in rows if not r['strict']},hard=hard,human=human,device=force,invalid_state=bad,
        counts=[n]*7,missing=invalid,median=med,tol=tol,ratio=ratios,over=over,hits=hits,walk=walk,gait=natural,
        passed=bool(walk and natural and legacy['walk'] and legacy['gait']))
INITS=read('inputs/controls.json')
def evaluate(root,cid,model,verify=False):
    rows=[]
    for i in range(24):
        path=Path(root)/f'{cid}-{i:02}.json';r=read(path)
        if verify:trajectory(r,path.with_suffix('.npz'),model)
        rows.append(r)
    score=group(rows,cid,sha(model));out=Path(root)/'scores'
    put(out/f'{cid}.json',score)
    fields='host cid index mode policy elapsed_s speed_m_s lateral_m complete strict fall first5 hard hard_human ankle_peak_deg hard_force reason alternating both_5s nsub'.split()
    table(out/f'{cid}.csv',[dict(**{k:r[k] for k in fields},errors=','.join(r['errors']),**dict(zip(LABELS,(r['gait'] or {}).get('worst',[])))) for r in rows])
    return score
if __name__=='__main__':
    for c in C:
        r=evaluate(sys.argv[1],c,T/'latest.npz',True)
        print(C[c],r['complete'],r['strict'],r['hard'],r['hits'],np.round(r['median'],4))
