"""A training-only probe of stochastic early recovery with no human optimizer changes."""
from dispatch import *
import focus
NAME='sequential-037-bare'
LEVELS=(.5,1.,2.,4.)
TRIALS=12
def generate(bad,ordinary):
    if len(bad)!=7 or len(set(bad))!=7 or set(bad)&set(ordinary) or len(set(ordinary))<7:
        raise ValueError('unmatched training cohorts')
    rng=np.random.default_rng(np.random.SeedSequence([5601,251]))
    selected=list(sorted(map(int,rng.choice(ordinary,7,replace=False))))
    return [(i,k,j,i in bad) for j in range(TRIALS) for i in list(bad)+selected for k in LEVELS]
def draw(i,j):
    return np.random.default_rng(np.random.SeedSequence([5601,712,i,j])).standard_normal((5*HZ,26),dtype=np.float32)
def simulate_start(e,h,w,std,task):
    i,k,j,risk=task
    e.reset(i)
    noise=draw(i,j);sig=np.asarray(std,np.float32)*np.float32(k)
    n=0;clipped=0
    for eps in noise:
        obs=e.observe();obs[64]=.9
        a=h.actor(w,obs)+sig*eps
        clipped+=np.count_nonzero(abs(a)>1.)
        e.step(a,np.zeros(2));n+=1
        if not np.isfinite(e.d.qpos).all() or e.d.warning.number.any():raise ArithmeticError('invalid')
        if e.fell:break
    return dict(index=i,high_risk=risk,scale=k,replicate=j,fall=e.fell,n=n,clip=float(clipped)/(26*n),
                lateral=e.prev_y-e.y0,distance=float(e.d.qpos[e.x]-e.x0),time=float(e.d.time))
def initialize(std):
    global env,actor,w,sigma
    try:os.sched_setscheduler(0,os.SCHED_IDLE,os.sched_param(0))
    except PermissionError:os.nice(15)
    env=environment('bare',bank('train'));actor=host()[0]
    w=actor_weights(STAGE/'checkpoints/A'/NAME/'latest.npz')
    sigma=std
def one(task):
    lease(120)
    return simulate_start(env,actor,w,sigma,task)
def summarize(rows):
    stats=[]
    seen={(r['index'],r['scale'],r['replicate']) for r in rows}
    assert len(rows)==len(seen)==14*len(LEVELS)*TRIALS
    for group in [True,False]:
        for k in LEVELS:
            t=[r for r in rows if r['scale']==k and r['high_risk']==group]
            assert len(t)==7*TRIALS
            ok=[r for r in t if not r['fall']]
            stats.append(dict(high_risk=group,scale=k,n=len(t),no_fall=len(ok),starts=len(set(r['index'] for r in ok)),
                  mean_time=np.mean([r['time'] for r in t]),clip_fraction=np.mean([r['clip'] for r in t])))
    return stats
def main():
    if H!='A':raise ValueError('A only')
    verify_start();wait_peers()
    dest=HISTORY/'exploration.json'
    if dest.exists():
        assert read(dest)['code']==sha(__file__)
        return
    base=STAGE/'support/A/landing'
    proof=focus.register(base,HISTORY/'focus.json')
    ck=STAGE/'checkpoints/A'/NAME/'latest.pt'
    z=load_ck(torchlib(),ck)
    std=z['std'].cpu().numpy().reshape(26)
    digest=sha(ck.with_suffix('.npz'))
    assert digest==read(SH/NAME/'gate.json')['weights']
    ordinary=[]
    for i in range(96):
        row=read(base/NAME/f'{i:02}.json')
        assert row['weights']==digest and row['starts']==proof['bank'] and row['train_only'] and not row['selection']
        if not row['fall'] and not row['hard'] and i not in proof['high_risk']:ordinary.append(i)
    tasks=generate(proof['high_risk'],ordinary)
    with ProcessPoolExecutor(min(4,capacity()['workers']),initializer=initialize,initargs=(std,)) as pool:
        rows=list(pool.map(one,tasks,chunksize=2))
    summary=summarize(rows)
    put(dest,dict(policy=digest,source=sha(ck),code=sha(__file__),train_only=True,ranked=False,
        bootstrap=False,std=std,proof=proof,rows=rows,stats=summary,environment_steps=sum(x['n'] for x in rows),
        limitation='Training-style stochastic rollouts. Short survival only. No limit or gait claims. No model selection.'))
    print([(s['high_risk'],s['scale'],s['no_fall'],s['starts']) for s in summary])
if __name__=='__main__':
    with lock(ROOT/'ops/locks/exploration'):main()
