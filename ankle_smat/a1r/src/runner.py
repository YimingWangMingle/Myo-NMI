"""Human-only learner, deterministic full rollouts and explicit checkpoint boundaries."""
from host_gate import require_worker
require_worker()
from ppo import *
from tasks import pool,simulate
from judge import evaluate
def proposal(stage,mode,variant,seed,parent,legal,hard,change,expected,**params):
    allow(stage,'human',mode)
    if variant not in ('ppo','recovery','gait','joint','smoke'):raise ValueError('arm')
    seed=int(seed)
    assert len(legal)==len(set(legal)) and set(legal)<=set(range(96)) and set(hard)<=set(legal)
    c=dict(stage=stage,mode=mode,variant=variant,seed=seed,legal=legal,difficult=hard,change=change,expected=expected,
        parent=sha(parent),protocol=sha('protocol.yaml'),lock=sha('inputs.lock.json'),steps=W['aligned_steps'],reference=sha('reference/dev_reference.npz'),
        input_speed=.90,lr_h=W['lr_h'],lr_value=W['lr_value'],kl_stop=W['kl'],onset_weight=1.,rom=2.,horizons=[5,30,90],
        **{k:v for k,v in W['base_reward_weights'].items() if not k.startswith('exo') and k!='saturation'},
        natural=variant in ['joint','gait','smoke'],recover=variant in ['joint','recovery'],mix=.33,aux=1.0,bc_steps=192,bc_lr=.000075,keep=1.,
        reward=dict(weights=[1.8,.8,1.6,.4,.4,.2,.25,.5,.4,.2],focus=.0,gain=1.))
    assert set(params)<={'lr_h','kl_stop','mix','reward','onset_weight','aux','bc_steps','keep','bc_lr','rom','speed','fall','lateral_velocity','teacher'}
    c.update(params)
    return c
def smoke():
    check();valid()
    assert read(LOG/'r0-recheck.json')['n']==read(LOG/'r0.json')['n'] and not read(LOG/'r0.json')['diff']
    permit=read('queue/smoke.json')
    assert permit['issuer']=='A' and permit['scope']=='R0' and permit['count']==72 and permit['lock']==valid()
    dest=OUT/'smoke';dest.mkdir(exist_ok=True)
    if (dest/'PASS.json').exists():return
    parent=T/'latest.pt'
    # Both branches resume from exactly the same on-policy rollout boundary.
    c=proposal('R0_baseline','bare','smoke',P['seed'],parent,permit['legal'],[],'resume','identical reload')
    c['steps']=2*BATCH
    n=min(8,capacity()['workers'])
    put(dest/'config.json',c)
    def create():
        return PPO(c,parent,dest,n)
    a=create()
    try:
        if a.steps==0:
            a.train_batch();a.save('latest');put(dest/'interrupt.json',dict(at=time.time(),steps=a.steps,actor=sha(dest/'latest.npz')))
        assert a.steps==BATCH
        a.train_batch();ref=pack(a.pi);v=pack(a.v);proof=[arr(s['state']) for s in a.lanes];reference_log=a.logs[-1]
    finally:a.close()
    b=create()
    try:
        assert b.steps==BATCH
        b.train_batch()
        assert all(np.array_equal(x,y) for x,y in zip(ref+v,pack(b.pi)+pack(b.v),strict=True))
        assert proof==[arr(s['state']) for s in b.lanes]
        b.save('reloaded')
        saved=load_ck(b.T,dest/'reloaded.pt')
        assert saved['added']==8192 and saved['step']==12218368
    finally:b.close()
    m=dest/'reloaded.npz'
    for x,y in zip(weights(m),ref,strict=True):np.testing.assert_array_equal(x,y)
    a=simulate(2,0,dest/'evaluation.npz',5,policy=m,split='train')
    put(dest/'evaluation.json',a)
    for args in [('A2',),('R0_baseline','device')]:
        try:allow(*args)
        except ValueError:continue
        raise AssertionError('scope')
    put(dest/'PASS.json',dict(resume_exact=True,stop='SMOKE_STOPPED',physical_samples=3*BATCH,unique=2*BATCH,rerun=BATCH,steps=b.steps,
        SHA=sha(m),parent=sha(parent),initial_inherited=P['inherited'],evaluation=a['action_hash'],selected=False,worker=n,code=signature(),time=time.time()))
    print('smoke PASS',H)
if __name__=='__main__':
    if sys.argv[1:]!=['smoke']:raise SystemExit(2)
    with lock(WORK/'smoke.lock'):smoke()
