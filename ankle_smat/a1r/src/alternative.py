"""Reconstruct a single, non-selected *training* proposal without mixing network checkpoints."""
from host_gate import require_worker
require_worker()
from stance_study import *
from support_profile import cycle_signals
def ranking(v):
    orig=v['validation'][0]
    ans=[]
    for i,item in enumerate(v['validation']):
        if i==0 or i==v['selected']:continue
        assert [x['i'] for x in item['all']]==v['checked']
        assert all(x['split']=='train' for x in item['all'])
        ok=[r for r in item['all'][:10] if r['ok'] and r.get('release')]
        if len(ok)<8 or item['hard']>3:continue
        y=np.array([[u['err'][1],u['err'][3],u['release']['locked'],u['speed'],abs(u['drift']),u['repeated']] for u in ok])
        theta,force,rigid,speed,drift,repeat=y.mean(0)
        if rigid>.79 or speed<.72 or speed>1.065 or theta>10.5 or force>.36:continue
        cost=theta*.49+force*8+rigid*1.45+abs(speed-.90)*3+.32*drift+.16*repeat+.13*(10-len(ok))+.065*item['hard']-.039*item['safe']
        ans.append(dict(index=i,cost=float(cost),observed=len(ok),safe=item['safe'],recovery=item['recovery'],hard=item['hard'],mean=y.mean(0).tolist()))
    return sorted(ans,key=lambda t:t['cost'])
def restore_candidate(root,idx,parent):
    proof=read(root/'summary.json')
    assert proof['spec']['split']=='train' and proof['spec']['groups']==LABELS and proof['spec']['trainable']=='human' and proof['spec']['mode']=='bare'
    assert proof['spec']['design']==sha('src/stance_study.py') and proof['spec']['calibration']==sha('src/stance_basis.py')
    assert proof['parent']==sha(parent)==proof['spec']['parent'] and not proof['ppo']
    assert sha(root/'initial.npz')==proof['proposal']
    validation=root/'validation.npz';receipt=read(root/'validation.complete')
    assert receipt['archive']==sha(validation) and receipt['rows']==sha(root/'validation.json')
    v=read('queue/stride.json')
    assert sorted(proof['spec']['normal']+proof['spec']['hard'])==sorted(v['legal'])
    assert proof['checked']==proof['spec']['normal'][-10:]+proof['spec']['hard'][4:]
    with np.load(validation) as f:
        b=f['basis'];z=f['input']
        assert f['ids'].tolist()==proof['checked'] and z.shape==(len(proof['validation']),len(LABELS))
        unique,reverse=np.unique(z,axis=0,return_inverse=True)
        np.testing.assert_array_equal(unique,f['coeff'])
        rows=read(root/'validation.json');m=len(proof['checked'])
        k=int(reverse.ravel()[idx]);ref=proof['validation'][idx]['all']
        assert rows[k*m:k*m+m]==ref and all(r['split']=='train' for r in ref)
    w=weights(parent)
    for original,new in zip(weights(root/'initial.npz'),stance.net(w,b,z[proof['selected']]),strict=True):
        np.testing.assert_array_equal(original,new)
    alt=stance.net(w,b,z[idx])
    assert idx>0 and idx!=proof['selected']
    assert all(np.isfinite(x).all() for x in alt)
    for a,v in zip(alt[:4],w[:4],strict=True):np.testing.assert_array_equal(a,v)
    return alt
def profile(name):
    assert require_worker() in ('A','B')
    h=name[6]
    f=Path('servers',h,'output/candidates',name)
    d=read(Path('servers',h,'output/decisions',name+'.json'))
    p=f.parent/d['parent']/'latest.npz'
    a=read(f/'search/summary.json')
    choices=ranking(a)
    if not choices:print(name,'none');return
    w=weights(p);z=restore_candidate(f/'search',choices[0]['index'],p)
    ids=read('queue/stride.json')['normal'][:8]
    with concurrent.futures.ProcessPoolExecutor(5,mp_context=multiprocessing.get_context('fork'),initializer=init_worker) as pool:
        entries=list(pool.map(serialize_sweep,[(i,620,t,True) for t in [w,z] for i in ids]))
    ok=[i for i in range(len(ids)) if entries[i][0]['ok'] and entries[i+len(ids)][0]['ok']]
    if not ok:print(name,'unpaired');return
    cmp=[];report=[]
    for offset in [0,len(ids)]:
        pairs=[entries[i+offset] for i in ok]
        curves=np.concatenate([cycle_signals(t,sim().mg)[0] for r,t in pairs])
        cmp.append(curves)
        report.append(dict(events=len(curves),average=curves.mean(0),summary=np.mean([[r['err'][1],r['err'][3],r['speed'],abs(r['drift'])] for r,t in pairs],0)))
    archive=LOG/('origin-'+name+'.npz')
    compressed(archive,parent=cmp[0],alternative=cmp[1])
    put(archive.with_suffix('.json'),dict(platform=H,split='train',used=ids,paired=ok,source=sha('src/alternative.py'),parent=sha(p),proposal=choices[0],
            stage=sha(f/'search/summary.json'),archive=sha(archive),stats=report,rows=[r for r,t in entries],physical=sum(r['nsub'] for r,t in entries)))
    print(name,choices[0]['index'],len(ok),np.round(np.array([s['summary'] for s in report]),3))
    print('alt knee',np.round(cmp[1][:,1,::10].mean(0),1),'force',np.round(cmp[1][:,3,::10].mean(0),2))
if __name__=='__main__':
    for n in sys.argv[1:]:profile(n)
