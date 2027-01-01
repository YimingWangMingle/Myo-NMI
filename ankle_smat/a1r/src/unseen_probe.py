"""Re-test extreme two- and three-case scores on ten ordinary training resets. No development data."""
from host_gate import require_worker
require_worker()
from exchange_study import *
def get_candidate(root,epoch,choice):
    q=read(root/'summary.json');c=q['spec']
    v=read('queue/stride.json')
    assert c['mode']=='bare' and c['trainable']=='human' and c['split']=='train' and not q['ppo']
    assert sorted(c['normal'])==sorted(v['normal']) and sorted(c['normal']+c['hard'])==sorted(v['legal'])
    assert sha(root/'initial.npz')==q['proposal']
    ids=q['epochs'][epoch]['episode'];assert set(ids)<=set(c['normal']) and len(set(ids))>=2
    f=root/f'epoch-{epoch:03}.npz';proof=read(f.with_suffix('.complete'))
    assert proof['archive']==sha(f) and proof['rows']==sha(f.with_suffix('.json'))
    report=read(f.with_suffix('.json'))
    if 'initial_source' in q:
        path=root/'source-actor.npz'
        assert q['initial_source']==sha(path)
    else:
        source=read(root.parents[2]/'decisions'/(root.parent.name+'.json'))['parent'].removeprefix('import-')
        assert source.startswith('cycle-') and Path(source).name==source and source[6] in 'AB'
        path=Path('servers',source[6],'output/candidates',source,'latest.npz')
        assert sha(path)==q['parent']
    w=weights(path)
    with np.load(f) as z:
        np.testing.assert_array_equal(z['ids'],ids)
        x=z['coeff'][choice];base=z['basis']
        sub=report[len(ids)*choice:len(ids)*(choice+1)]
        assert [r['i'] for r in sub]==ids and all(r['ok'] and r['split']=='train' for r in sub)
    with np.load(root/'validation.npz') as a:
        np.testing.assert_array_equal(a['basis'],base)
        selected=a['input'][q['selected']]
    actor=lambda a:ex.project_finite(w,base,a,ex.GROUPS)
    for u,o in zip(weights(root/'initial.npz'),actor(selected),strict=True):np.testing.assert_array_equal(u,o)
    eligible=[i for i in c['normal'][-10:] if i not in ids]
    assert len(eligible)==10 and len(set(eligible))==10
    return actor(x),w,eligible,sub,proof
def compare_once(key,j,z):
    assert require_worker() in ('A','B')
    name='cycle-'+key[0]+'-'+key[1:].zfill(5)
    root=Path('servers',name[6],'output/candidates',name,'search')
    w,u,ids,trial,evidence=get_candidate(root,j,z)
    with concurrent.futures.ProcessPoolExecutor(5,mp_context=multiprocessing.get_context('fork'),initializer=init_worker) as pool:
        records=list(pool.map(checked_packet,[(i,720,actor) for actor in [u,w] for i in ids]))
    obs=[r for r,y in records]
    path=Path('logs',f'headroom-{name}-{j}-{z}')
    compressed(path.with_suffix('.npz'),wave=np.stack([t if t is not None else np.zeros(816) for r,t in records]))
    put(path.with_suffix('.json'),dict(candidate=name,index=z,epoch=j,source=sha('src/unseen_probe.py'),original=trial,
        evidence=evidence,summary=sha(root/'summary.json'),used=ids,split='train',platform=H,rows=obs,physical=sum(r['nsub'] for r in obs),archive=sha(path.with_suffix('.npz'))))
    f=lambda rows:np.round(np.mean([[r['err'][1],r['err'][3],r['err'][4],r['speed'],abs(r['drift']),r['repeated']] for r in rows],0),3) if rows else '-'
    good=[r for r in obs[10:] if r['ok']]
    print(key,j,z,'coarse',f(trial),'repeat',len(good),f(good),'fast stable',sum(.81<=r['speed']<=.99 and abs(r['drift'])<.45 and r['repeated']==0 for r in good),flush=True)
if __name__=='__main__':
    for tag in sys.argv[1:]:
        key,epoch,z=tag.split('-');compare_once(key,int(epoch),int(z))
