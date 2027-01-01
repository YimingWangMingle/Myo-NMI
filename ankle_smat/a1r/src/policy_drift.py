"""Paired human policy comparisons on 18 training starts, with no teaching or development data."""
from host_gate import require_worker
require_worker()
from moment_probe import *
def diagnose(tag,pool):
    assert require_worker() in ('A','B') and tag[:8] in ('cycle-A-','cycle-B-')
    folder=Path('servers',tag[6],'output/candidates',tag)
    receipt=read(Path('logs',tag[6]+'-candidates-'+tag+'-sync.json'))
    assert receipt['verified']
    q=read(folder/'search/summary.json');spec=q['spec']
    ids=q['checked'];assert spec['mode']=='bare' and spec['split']=='train' and spec['trainable']=='human'
    assert ids==spec['normal'][-10:]+spec['hard'][4:] and len(set(ids))==18
    assert set(ids)<=set(read('queue/stride.json')['legal']) and set(ids).isdisjoint(q['probe'])
    path=Path('logs','drift-study',tag)
    path.mkdir(parents=True,exist_ok=True)
    if (path/'summary.json').exists():
        old=read(path/'summary.json')
        assert old['source']==sha('src/policy_drift.py') and old['actor']==sha(folder/'latest.npz')
        return
    init=read(folder/'initialization.json')
    seq=[read(p) for p in Path('servers',tag[6],'output/registry').glob('*.json')]
    parent=next(t for t in seq if t['trained']['snapshot']==init['parent'])
    parent_path=folder.parent/parent['candidate']/'latest.npz'
    files=[parent_path,folder/'pre_ppo.npz',folder/'latest.npz']
    codes=[sha(p) for p in files]
    assert codes[0]==q['parent']==parent['sha'] and codes[1]==q['proposal']==receipt['files']['pre_ppo.npz'] and codes[2]==receipt['files']['latest.npz']
    cases=[weights(p) for p in files]
    seen=sorted(set(codes))
    jobs=[(i,1110,cases[codes.index(code)]) for code in seen for i in ids]
    check();work=list(pool.map(packet_moment,jobs))
    assert all(r['i']==ids[j%18] and r['split']=='train' for j,(r,y) in enumerate(work))
    phys=sum(r['nsub'] for r,y in work)
    compressed(path/'errors.npz',wave=[y if r['ok'] else np.zeros(816) for r,y in work])
    put(path/'profile.json',[r for r,y in work])
    def subset(code):
        k=18*seen.index(code);return work[k:k+18]
    groups=list(map(subset,codes))
    valid=[j for j in range(10) if all(g[j][0]['ok'] for g in groups)]
    stats=[]
    for g in groups:
        both=[g[i] for i in valid]
        moments=[r['knee'] for r,y in both]
        stats.append(dict(normal=profile(g[:10]),difficult=profile(g[10:]),matched=profile(both),
              pressure=np.mean(moments,(0,1)) if moments else None))
    # Read original training-only holdout observations to measure the policy displacement, not a trajectory distance.
    collected=[]
    for i in ids:
        f=folder/f'search/heldout/{i:02}.npz'
        r=read(f.with_suffix('.json'))
        assert r['split']=='train' and r['i']==i and sha(f)==r['archive']==receipt['files'][str(f.relative_to(folder))]
        with np.load(f) as z:collected.append(z['obs'][::5])
    X=np.vstack(collected)
    A=[run_network(w,X)[2] for w in cases]
    def distance(i,j):return float(np.sqrt(np.mean((A[i]-A[j])**2)))
    d01=A[1]-A[0];d12=A[2]-A[1];product=np.sum(d01*d12)
    norms=[distance(0,1),distance(1,2),distance(0,2)]
    alignment=None if not norms[0] else product/(norms[0]*norms[1]*d01.size)
    put(path/'summary.json',dict(tag=tag,policy=codes,actor=codes[-1],parent=parent['candidate'],selection=q['selected'],split='train',platform=H,
        ids=ids,held=sha(folder/'search/summary.json'),magnitude=norms,projection=alignment,frames=len(X),unique=seen,statistics=stats,matched=[ids[i] for i in valid],
        physical=phys,source=sha('src/policy_drift.py'),input=sha('src/moment_probe.py'),wave=sha(path/'errors.npz'),records=sha(path/'profile.json'),ppo=False))
    print(tag,q['selected'],len(valid),np.round(norms,4),[(s['normal']['safe'],s['difficult']['safe'],s['normal']['hard']+s['difficult']['hard']) for s in stats],flush=True)
def main():
    tags=[f'cycle-A-{i:05}' for i in (169,170,173,176,177,178,179,180,181)]+[f'cycle-B-{i:05}' for i in (59,60,61,62)]
    with concurrent.futures.ProcessPoolExecutor(5,mp_context=multiprocessing.get_context('fork'),initializer=init_worker) as pool:
        for tag in tags:diagnose(tag,pool)
if __name__=='__main__':main()
