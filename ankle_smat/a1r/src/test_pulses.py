from host_gate import require_worker
require_worker()
import unittest
import pulse_run as ctrl
from pulse_study import *
class ImpulseResponses(unittest.TestCase):
    def setUp(self):
        ctrl.setup_pulses()
        self.p=T/'latest.npz'
        self.c=pulse_plan(self.p,read('queue/stride.json'),2,8156)
    def test_scope(self):
        c=self.c;validate(c)
        self.assertIs(ctrl.opt.optimize,study_pulses)
        self.assertIs(ctrl.s.recipe,ctrl.recipe_pulses)
        self.assertIs(cohort.wf.packet,checked_packet)
        self.assertEqual(ctrl.parent_pulses([],dict(balanced='f'),3,True),'f')
        for change in [dict(mode='passive'),dict(split='dev'),dict(trainable='exo'),dict(normal=c['normal'][1:]),dict(groups=['wrong']),dict(identification='x'),dict(ridge=-1)]:
            with self.assertRaises(AssertionError):validate(dict(c,**change))
        with self.assertRaises(ValueError):bank('formal')
        with self.assertRaises(ValueError):allow('A2')
    def test_clone(self):
        w=weights(self.p);x=np.zeros(len(PROBES));x[PROBES.index((-5,1,11))]=.34
        u=perturb(0,x)
        np.testing.assert_array_equal(u[:,0:13],0.)
        self.assertAlmostEqual(u[OFFSET-5,24],.34)
        self.assertAlmostEqual(u.sum(),1.02)
        ids=read('queue/stride.json')['normal'][:4]
        with concurrent.futures.ProcessPoolExecutor(2,mp_context=multiprocessing.get_context('fork'),initializer=init_worker) as pool:
            cases=list(pool.map(stride_from,[(i,j%2,w) for j,i in enumerate(ids)]))
            good=[k for k in cases if k['found']]
            self.assertGreaterEqual(len(good),2)
            d=good[0]
            empty=perturb(d['leg'],np.zeros_like(x))
            sims=list(pool.map(test_one,[(d,w,z) for z in [empty,perturb(d['leg'],x),empty]]))
            self.assertEqual(sims[0][0],DURATION*24)
            self.assertEqual(sims[0][1][0],0)
            np.testing.assert_array_equal(sims[0][1],sims[-1][1])
            with self.assertRaises(AssertionError):pool.submit(test_one,(dict(d,split='dev'),w,empty)).result()
        self.assertTrue(np.isfinite(sims[0][1]).all())
    def test_calibration(self):
        rng=np.random.default_rng(234);dim=len(NAMES)
        y=targets()+rng.normal(0,.1,(5,1+2*len(PROBES),len(KEYS)))
        y[:,:,[2,3,4]]-=6.;y[:,1]=np.nan
        v,_=solve_moves(y)
        self.assertTrue(np.isfinite(v).all() and np.abs(v).max()<=.34*1.14)
        w=weights(self.p);simulations=[serialize_sweep((i,297,w,True)) for i in read('queue/stride.json')['normal'][:3]]
        fit,q=dictionary.basis(w,1,[x for r,x in simulations if r['ok']],pulse=y,guard=.55)
        for a,b in zip(dictionary.apply(w,fit,np.zeros(dim)),w,strict=True):np.testing.assert_array_equal(a,b)
        c=self.c;mean=np.zeros(dim);M=np.eye(dim)*.0005;cov=np.eye(dim)*.025
        z=sampling(rng,40,0,mean,cov,mean,mean,c,M)
        np.testing.assert_allclose(z[8:24],-z[24:])
        r,v=checked_packet((read('queue/stride.json')['normal'][0],266,w))
        self.assertTrue(r['ok'])
        pairs=[(r,v+u[0]*.12) for u in z for _ in range(2)]
        delta,n,g=inverse_pairs(z,pairs,c)
        self.assertEqual(n,16);self.assertTrue(np.isfinite(delta).all() and g>=0)
        next_batch=adapt(z,pairs,mean,cov,mean,c,0)
        self.assertGreater(np.linalg.eigvalsh(next_batch[1])[0],0)
        self.assertEqual(inverse_pairs(z,[(dict(ok=False),None)]*80,c),(None,0,0.))
if __name__=='__main__':unittest.main()
