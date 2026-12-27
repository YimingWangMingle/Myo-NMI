"""Isolate the history-only effect for a fixed C1 takeover on all available development starts.

Do not pass these rows to human selection. Keep the original reset scoring for every guard.
"""
from c2common import *
from c2plots import write,export,plt
import multiprocessing as mp

D=R/'diagnostics'
idx={}
def use_history(split,i,mode,speed,human,dev):
    w,pi,z=original(split,i,mode,speed,human,dev)
    assert mode=='passive' and pi is None and split in idx
    h=idx[split][i]
    assert arrsha(z['state'][i])==h['state'] and not w.hist.any()
    assert abs(w.d.body('pelvis').xpos[1]-h['initial_y'])<1.e-9
    assert w.path_width in (66,67)
    np.testing.assert_array_equal(w.d.act,h['act'])
    before=w.obs()
    w.line_y=h['line'];w.path_prev=h['previous'];w.path_vy=h['path_speed']
    np.testing.assert_array_equal(w.obs()[:65],before[:65])
    return w,pi,z

def run():
    global original
    budget(320);assert H=='A'
    records=get(D/'switch.json')
    p0.init()
    original=p0.start
    p0.cache['paired']=readbank(D/'aligned.npz')
    out=D/'history';out.mkdir(exist_ok=True)
    lock(out/'protocol.json',dict(human=sha(S/'human.npz'),switch=sha(D/'switch.json'),
         wide=sha(path('wide')),aligned=sha(D/'aligned.npz'),script=sha(__file__)))
    compare=[];summary=[]
    fig,ax=plt.subplots(1,2,figsize=(10,4.6),sharex=True,sharey=True)
    for j,(split,tag,folder) in enumerate([('wide','old','baseline'),('paired','new','current-current')]):
        idx[split]={r['index']:r[tag] for r in records if tag in r}
        original_rows={r['index']:r for r in get(D/folder/'summary.json') if r['mode']=='passive'}
        assert set(idx[split])==set(original_rows)
        trials=[(split,i,'passive',out/tag,S/'human.npz',None,1.25,'screen') for i in sorted(idx[split])]
        p0.start=use_history
        try:
            with mp.get_context('fork').Pool(N) as pool:rows=pool.map(p0.episode,trials,chunksize=1)
        finally:p0.start=original
        dump(out/tag/'summary.json',rows)
        for r in rows:
            i=r['index'];pre=original_rows[i];h=idx[split][i]
            assert r['start_sha']==pre['start_sha'] and r['human']==pre['human']
            compare.append(dict(generator=tag,source=r['source'],index=i,prior_y=h['initial_y']-h['line'],
                 path_speed=h['path_speed'],reset_seconds=pre['seconds'],retained_seconds=r['seconds'],
                 reset_pass=pre['passed'],retained_pass=r['passed'],reset_drift=pre['dy'],retained_drift=r['dy'],
                 reset_speed=pre['speed'],retained_speed=r['speed']))
        z=[v for v in compare if v['generator']==tag]
        meta=dict(generator=tag,attempts=24,generated=len(z),reset_complete=sum(r['completed'] for r in original_rows.values()),
             kept_complete=sum(r['completed'] for r in rows),reset_pass=sum(v['reset_pass'] for v in z),
             kept_pass=sum(v['retained_pass'] for v in z),lost=sum(v['reset_pass'] and not v['retained_pass'] for v in z),
             gained=sum(not v['reset_pass'] and v['retained_pass'] for v in z))
        summary.append(meta);print(meta)
        panel=ax[j]
        panel.plot([0,90],[0,90],ls='--',c='#8393a7')
        for x,y in set((v['reset_seconds'],v['retained_seconds']) for v in z):
            n=sum((v['reset_seconds'],v['retained_seconds'])==(x,y) for v in z)
            panel.scatter(x,y,color='#1f747a',s=28*n,alpha=.65)
        panel.set(xlim=(-4,94),ylim=(-4,94),xlabel='Original path reset (seconds)')
        panel.set_title(('Original' if j==0 else 'C1')+f' generator  /  {len(z)} valid of 24',loc='left',fontweight='bold')
        panel.spines[['right','top']].set_visible(False)
    write(out/'start-history.csv',compare);write(R/'charts/history.csv',summary)
    ax[0].set_ylabel('Retained path history (seconds)')
    fig.suptitle('C1 takeover   /   same physical state, changed path memory only',fontsize=14)
    fig.tight_layout();export(fig,R/'charts/history.png')
if __name__=='__main__':run()
