from host_gate import require_worker
require_worker()
from unittest import TestCase,main
from tempfile import TemporaryDirectory
from tangent_study import *
import tangent_run as service
class Constrained(TestCase):
    def setUp(self):
        self.path=T/'latest.npz';self.w=weights(self.path);self.v=read('queue/stride.json')
        self.c=settings(self.path,self.v,0,87026)
        service.setup_tangent()
    def test_locks(self):
        validate(self.c)
        self.assertIs(service.s.recipe,service.recipe_tangent)
        self.assertIs(prior.optimization,optimization)
        self.assertIs(service.prior.restore_contact,service.last.prior.restore_contact)
        self.assertIs(block.PPO,prior.DeepLearner)
        self.assertEqual(len(service.module_ids()),3)
        self.assertEqual(service.choose_seed([],dict(balanced='ok'),2,True),'ok')
        for flag in [dict(count=40),dict(split='dev'),dict(trainable='exo'),dict(mode='passive'),dict(fit_source='unused'),dict(normal=self.c['normal'][:10]),dict(epochs=100)]:
            with self.assertRaises(AssertionError):validate(dict(self.c,**flag))
        with self.assertRaises(ValueError):allow('A2')
        with self.assertRaises(ValueError):bank('test')
        if H in ('A','B'):self.assertEqual(service.signature_tangent()['tangent_fit.py'],sha('src/tangent_fit.py'))
    def test_constraint(self):
        rng=np.random.default_rng(1173)
        a=rng.normal(size=(200,12))
        gram=a.T@a+.1*np.eye(12)
        rhs=rng.normal(size=12);g=rng.normal(size=(12,2));target=np.array([.1,-.18])
        free,fixed=tangent(gram,rhs,g,target)
        np.testing.assert_allclose(g.T@fixed,target,rtol=1.e-8)
        np.testing.assert_allclose(gram@free,rhs,atol=1.e-10)
        a,b=tangent(gram,rhs,np.zeros_like(g),target)
        np.testing.assert_array_equal(a,b)
        bad=dict(ok=False,steps=410,limit=416,clearance=-.1)
        self.assertGreater(penalty(bad,None,self.c),145.)
        baseline=dict(eligible=9,hard=1,safe=8,recovery=6,loss=5)
        self.assertEqual(choose_head([baseline,dict(baseline,safe=4,loss=1),dict(baseline,hard=2,loss=1),dict(baseline,loss=2)]),3)
    def test_rollout(self):
        c=self.c;w=self.w;ids=c['normal'][:6]
        with TemporaryDirectory(dir='logs') as td, concurrent.futures.ProcessPoolExecutor(2,mp_context=multiprocessing.get_context('fork'),initializer=init_worker) as pool:
            dst=Path(td)
            seq=list(pool.map(serialize_sweep,[(i,264,w,True) for i in ids]))
            items=[x for r,x in seq if r['ok']]
            use=[r['i'] for r,x in seq if r['ok']][:1]
            self.assertTrue(use)
            basis,fit,x=inverse_basis(w,c,items)
            zero=np.zeros(NCOEF);m=action_metric(w,basis,x[::3])
            self.assertTrue(np.isfinite(m).all())
            for a,b in zip(project(w,basis,zero),w,strict=True):np.testing.assert_array_equal(a,b)
            z=design(np.random.default_rng(4),2,.055)
            self.assertEqual(z.shape,(12,NCOEF))
            probe=[zero,zero,z[0]]
            a,ns,t=estimate(pool,dst,'check',w,basis,probe,use,264,c)
            b,s,k=estimate(None,dst,'check',w,basis,probe,use,264,c)
            self.assertEqual((ns,t),(s,k));self.assertLessEqual(ns,264*24*2)
            self.assertEqual(grade(a[0],c),grade(b[1],c))
            with self.assertRaises(AssertionError):estimate(None,dst,'check',w,basis,probe,use,370,c)
            with self.assertRaises(AssertionError):estimate(None,dst,'check',w,basis,probe,c['normal'][-1:],264,c)
            state=dict(actor=zero,base=a[0],path=zero,scale=c['scale'])
            def exhibit(label,params):
                self.assertTrue(np.all(np.isfinite(params)))
                return [a[0]]*len(params)
            change,report=trial_step(exhibit,state,c,np.random.default_rng(3),1,m)
            self.assertTrue(report['fit']);self.assertEqual(report['pairs'],12)
            self.assertEqual(report['index'],-1)
            np.testing.assert_array_equal(change['actor'],zero)
            fail=[(dict(ok=False),None)]
            self.assertIsNone(propose(z,a[0],[fail]*24,c)[0])
if __name__=='__main__':main()
