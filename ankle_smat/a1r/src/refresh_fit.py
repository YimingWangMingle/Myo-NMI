"""Fit one policy to newly recovered training actions, then let it walk unassisted before PPO."""
from host_gate import require_worker
require_worker()
from refresh_library import *
from toe_release import features_early
def maps(w,x,y,teach,keep):
    # First-order change of the existing human output layer. No policy ensembling.
    assert x.shape==(len(y),67) and y.shape==(len(teach),26)
    phi=features_early(w,x);a=np.tanh(phi[:,:128]@w[4].T+w[5])
    residual=np.clip((y-a)/np.maximum(.22,1.-a*a),-1.25,1.25)
    v=phi[teach];u=phi[~teach]
    C=v.T@v/len(v);K=u.T@u/len(u);R=v.T@residual[teach]/len(v)
    yield w
    for reg,ridge in [(keep,.00035),(keep*.26,.00007),(keep*2.4,.0025)]:
        G=np.linalg.solve(C+reg*K+np.eye(129)*ridge,R)
        # Limit shifts measured on untouched ordinary states, not on hard examples.
        m=np.sqrt(np.mean((u@G)**2))
        G*=min(1.,.09/max(float(m),1.e-9))
        for amount in (.24,.56,.94):
            z=w[:4]+((w[4]+amount*G[:128].T).astype('f'),(w[5]+amount*G[128]).astype('f'))
            assert all(np.isfinite(p).all() for p in z)
            yield z
def card(rows,hard):
    a=[r for r in rows if r['index'] in hard];b=[r for r in rows if r['index'] not in hard]
    def penalty(r):return abs(r['dy'])+.85*abs(r['speed']-.9)+.45*r['loss'] if r['valid'] else 1.
    return dict(good=sum(r['valid'] for r in b),difficult=sum(r['valid'] for r in a),violations=sum(r['first'] is not None for r in rows),
                normal=len(b),hard=len(a),loss=float(np.mean([penalty(r) for r in b])),early=sum(r['fall'] and r['ticks']<250 for r in rows))
def pick(cards):
    c=cards[0]
    ids=[i for i,r in enumerate(cards) if r['good']>=c['good'] and r['violations']<=c['violations'] and r['difficult']>=c['difficult'] and r['early']<=c['early']]
    def cost(i):
        r=cards[i];return 3*r['violations']+2*r['early']-2*r['difficult']-1.3*r['good']+.51*r['loss']
    return min(ids,key=cost)
def fit_and_verify(root,parent,path,teach,keep,slots=8):
    assert H=='A' and slots==8 or require_worker() in ('A','B')
    check();root.mkdir(parents=True,exist_ok=True)
    doc=read(teach/'summary.json');s=doc['meta'];assert s['parent']==sha(parent)
    v=read('queue/stride.json');hard=s['hard'];hold=[i for i in v['normal'] if i not in s['controls']][:12]
    assert len(hold)==12 and set(hold).isdisjoint(doc['accepted'])
    meta=dict(parent=sha(parent),teacher=sha(teach/'summary.json'),keep=keep,hard=hard,hold=hold,code=sha('src/refresh_fit.py'),
        split='train',mode='bare',trainable='human',ppo=False)
    if (root/'summary.json').exists():
        r=read(root/'summary.json');assert r['spec']==meta and r['proposal']==sha(path)
        return r
    start=time.time();cpu=measure()[0] if H=='A' else 0.
    x,y,d,records=fresh_samples(teach,'bare');w=weights(parent)
    files=[]
    for i,z in enumerate(maps(w,x,y,d,keep)):
        f=root/f'head-{i:02}.npz'
        if f.exists():
            for a,b in zip(weights(f),z,strict=True):np.testing.assert_array_equal(a,b)
        else:compressed(f,**{f'p{j}':a for j,a in enumerate(z)})
        files.append(f)
    tasks=hard+hold;trials=[]
    with concurrent.futures.ProcessPoolExecutor(slots,mp_context=multiprocessing.get_context('fork'),initializer=init_worker) as pool:
        for i,f in enumerate(files):
            batch=cache_jobs(pool,root,f'closed-{i:02}',[(k,f,EMPTY,500,None) for k in tasks])
            trials.append(batch)
    results=[card(group,hard) for group in trials];selected=pick(results)
    compressed(path,**{f'p{j}':a for j,a in enumerate(weights(files[selected]))})
    assert sha(path)==sha(files[selected])
    summary=dict(spec=meta,selected=selected,proposal=sha(path),results=results,rows=trials,records=records,models=[sha(x) for x in files],
            physical_steps=sum(r['steps'] for t in trials for r in t),control_steps=sum(r['ticks'] for t in trials for r in t),
            cpu_s=measure()[0]-cpu if H=='A' else None,wall=time.time()-start)
    put(root/'summary.json',summary);return summary
if __name__=='__main__':
    assert require_worker() in ('A','B')
    case=sys.argv[1]
    d=Path('logs')/('head-'+case)
    t=fit_and_verify(d,Path('servers/A/output/candidates')/case/'latest.npz',d/'initial.npz',Path('logs')/('fit-'+case),4.,5)
    print(t['selected'],[(x['difficult'],x['good'],x['violations'],x['early']) for x in t['results']])
