"""Check whether an isolated training response transfers to repeated unassisted walking."""
from host_gate import require_worker
require_worker()
from impact_basis import *
def pilot(tag,pool):
    assert require_worker() in ('A','B') and tag in ['cycle-A-00185','cycle-B-00067']
    d=Path('logs','project-'+tag);d.mkdir(exist_ok=True)
    p=Path('servers',tag[6],'output/candidates',tag,'latest.npz')
    v=read('queue/stride.json');n=v['normal']
    spec=dict(split='train',mode='bare',trainable='human',tag=tag,actor=sha(p),evidence=sha(SOURCE),pilot=sha('src/impact_pilot.py'),
        basis=sha('src/impact_basis.py'),build=n[:14],check=n[14:22],frames=554,ppo=False,loss='training simulation',settings=[])
    assert read('logs/'+tag[6]+'-candidates-'+tag+'-sync.json')['files']['latest.npz']==sha(p)
    assert set(spec['build']+spec['check']).isdisjoint(n[27:])
    if (d/'summary.json').exists():return
    w=weights(p)
    jobs=list(pool.map(serialize_sweep,[(i,365,w,True) for i in spec['build']]))
    assert all(r['split']=='train' and r['hash']==arr(bank('train')['state'][r['i']]) for r,_ in jobs)
    seq=[s for r,s in jobs if r['ok']]
    ns=sum(r['nsub'] for r,_ in jobs);start=time.time()
    c=dict(split='train',mode='bare',trainable='human',signals=signals_reference(),guard=.26,ridge_fit=.00035,amplitude=.58,
        observed=.24,offset=0,weights=[.25,2.2,.41,3.46,1.28,.91,1.])
    params=[np.ones(8),np.array([0.,1.,1.,0.]*2),np.array([0.,1.,1.,0.]+[0.]*4),
        np.array([0.]*4+[0.,1.,1.,0.]),np.array([.3,1.,.65,.34,.23,.46,.77,.42])]
    plans=[('all',.24,0),('early',.24,-1),('late',.24,1),('on_parent',0.,0),('on_release',.88,0)]
    for j,(label,rate,offset) in enumerate(plans):
        check()
        cfg=dict(c,observed=rate,offset=offset)
        beta,fit,X=project(w,seq,cfg)
        matrix=cf.sensitivity(w,X,lambda z:apply(w,beta,z),8)
        z=np.stack([a*g for a in params for g in (.32,.75,1.32)])
        if j==0:z=np.vstack([np.zeros(8),z])
        for a in z:assert np.isfinite(a).all()
        stamp=d/f'{label}.json';f=d/f'{label}.npz'
        meta=dict(config=cfg,basis=arr(beta),trials=arr(z),split='train',hold=spec['check'],source=spec['pilot'],parent=spec['actor'])
        if stamp.exists():
            rec=read(stamp);assert rec['meta']==meta and rec['raw']==sha(f)
        else:
            t=list(pool.map(sample,[(i,spec['frames'],apply(w,beta,a)) for a in z for i in spec['check']]))
            assert all(r['split']=='train' and r['i']==spec['check'][k%8] and r['hash']==arr(bank('train')['state'][r['i']]) for k,(r,y) in enumerate(t))
            compressed(f,basis=beta,params=z,cost=matrix,contacts=[y if y is not None else np.zeros((2,9,18)) for r,y in t])
            rows=[dict(choice=k,score=score_group(t[k*8:(k+1)*8],cfg),stats=summarize(t[k*8:(k+1)*8])) for k in range(len(z))]
            rec=dict(meta=meta,raw=sha(f),outcomes=rows,fit=fit,physical=sum(r['nsub'] for r,_ in t),episodes=[r for r,y in t])
            put(stamp,rec)
        ns+=rec['physical']
        spec['settings'].append(dict(label=label,sha=sha(stamp),physical=rec['physical'],fit=fit))
        if j==0:print(tag,'origin',rec['outcomes'][0],flush=True)
        print(tag,label,np.round([fit['projection'],fit['estimated'],fit['early']],4),flush=True)
        for u in sorted(rec['outcomes'][(1 if j==0 else 0):],key=lambda x:x['score'])[:2]:
            g=u['stats'];print((u['choice']-int(j==0))//3,round(z[u['choice']].max(),2),round(u['score'],2),g['safe'],g['hard'],
                np.round([g['avg_speed'],g['sharing'],g['median'][1],g['median'][3]],4) if g['valid'] else [],flush=True)
    put(d/'summary.json',dict(spec,seconds=time.time()-start,physical=ns))
if __name__=='__main__':
    with concurrent.futures.ProcessPoolExecutor(6,mp_context=multiprocessing.get_context('fork'),initializer=init_worker) as pool:
        for tag in ('cycle-A-00185','cycle-B-00067'):pilot(tag,pool)
