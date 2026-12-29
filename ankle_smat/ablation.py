"""Train-only speed-feature counterfactual, no policy, reference or state edits."""
from trials import *
from resources import lease,capacity
def run(case):
    i,feat=case
    lease(180);h,an=host();b,w=h.inputs()
    e=environment('bare',b);e.reset(i)
    a=e.observe()
    assert a[64]==1.25
    base=h.actor(w,a)
    a[64]=feat
    delta=float(np.max(abs(h.actor(w,a)-base)))
    path=[]
    for tick in range(1500):
        obs=e.observe();obs[64]=feat
        e.step(h.actor(w,obs),np.zeros(2))
        path.append([e.d.time,e.d.qpos[e.x]-e.x0,e.prev_y-e.y0,e.d.qpos[e.height],*e.d.qpos[[12,29]]])
        if e.fell:break
    compressed(A0/f'ablation/train-{i:02}-{feat}.npz',path=np.array(path))
    return dict(**e.summary(),i=i,feature=feat,action_max_change=delta)
if __name__=='__main__':
    preflight();field()
    ids=read(A0/'configs/splits.json')['train']['short']
    with ProcessPoolExecutor(capacity()['workers']) as pool:
        rows=list(pool.map(run,[(i,s) for i in ids for s in (1.25,.90)]))
    table(A0/'ablation/speed_feature.csv',rows)
    print('train-only counterfactual',[(s,sum(r['fall'] for r in rows if r['feature']==s)) for s in [1.25,.9]])
