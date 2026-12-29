"""Independent role A restart check for the optional correlated exploration branch."""
from ar_study import *
def run_test():
    verify_start();wait_peers()
    if H!='A':raise ValueError('A only')
    path=STAGE/'smoke/A/ar'
    code=sha(HERE/'ar_study.py')
    if (path/'passed.json').exists():
        assert read(path/'passed.json')['optimizer']==code
        return
    prior=read(HISTORY/'balance-proof.json')
    c=recipe(dict(mode='bare',seed=99018,repairs=['saturation','impact','startup','stratify','focus_starts']),prior)
    c.update(ar_lag=LAG,ar_code=code)
    init=STAGE/'checkpoints/A/sequential-047-bare/latest.pt'
    ht.ENV=Correlated('bare')
    worker=min(4,capacity()['workers'])
    def step():
        opt=Optimizer(c,init,path,worker)
        try:
            if opt.steps==0:
                opt.train_batch();opt.save('latest')
            assert opt.steps==BATCH
            r=opt.train_batch()
            assert r['actor_steps']>0 and np.isfinite(r['kl'])
            return dict(pi=[arr(x) for x in pack(opt.pi)],value=[arr(x) for x in pack(opt.v)],
                 lanes=[arr(a['state']) for a in opt.lanes],rng=opt.rng.bit_generator.state,
                 kl=float(r['kl']),accepted=int(r['actor_steps']))
        finally:opt.close()
    first=step();second=step()
    assert first==second
    put(path/'passed.json',dict(optimizer=code,restart=True,unique=BATCH*2,repeated_for_test=BATCH,initial=sha(init),
          certificate=first,seed=99018,selection=False,study=sha(__file__)))
    print('Verified policy, critic, minibatch RNG and all lanes on restart',first['accepted'],first['kl'])
if __name__=='__main__':
    with lock(ROOT/'ops/locks/ar-verify'):run_test()
