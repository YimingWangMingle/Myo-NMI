from host_gate import require_worker
require_worker()
import unittest
import transfer_run as ctrl
from transfer_fit import *
from support_profile import cycle_signals
class Roles(unittest.TestCase):
    def setUp(self):
        self.v=read('queue/stride.json')
        self.c=transfer_plan(T/'latest.npz',self.v,2,4902)
    def test_protection(self):
        rules(self.c)
        for key,value in [('split','dev'),('mode','active'),('trainable','exo'),('basis','x'),('normal',self.c['normal'][:-1]),('hard',self.c['normal'][:12])]:
            with self.assertRaises(AssertionError):rules(dict(self.c,**{key:value}))
        with self.assertRaises(ValueError):bank('formal')
        with self.assertRaises(ValueError):allow('A2')
        self.assertEqual(ctrl.origin([],dict(balanced='r'),1,True),'r')
    def test_training_selection(self):
        v=[dict(safe=10,recovery=6,hard=0,loss=9.),dict(safe=10,recovery=4,hard=1,loss=5.),dict(safe=10,recovery=7,hard=0,loss=8.7)]
        self.assertEqual(select_index(v,dict(guard='recovery')),2)
        self.assertEqual(select_index(v,dict(guard='shape')),1)
        self.assertEqual(select_index(v[:1],dict(guard='shape')),0)
    def test_search(self):
        ctrl.configure_transfer()
        self.assertIs(ctrl.opt.optimize,transfer_search)
        self.assertIs(ctrl.s.recipe,ctrl.assemble)
        w=weights(T/'latest.npz')
        c=self.c;D=len(CHANNELS)
        with concurrent.futures.ProcessPoolExecutor(2,mp_context=multiprocessing.get_context('fork'),initializer=init_worker) as pool:
            r,t=pool.submit(wf._original_sweep,(0,350,w,True)).result()
            curves,stats=cycle_signals(t,sim().mg)
            self.assertEqual(curves.shape[0],len(stats));self.assertEqual(curves.shape[-1],101)
            for k in (1,2,3):
                beta,fit=fit_transfer(w,k,[t])
                self.assertEqual(beta.shape,(D,26,129))
                self.assertTrue(np.isfinite(fit['rmse']).all())
            def net(z):return tb.actor(w,beta,z)
            for a,b in zip(w,net(np.zeros(D)),strict=True):np.testing.assert_array_equal(a,b)
            mat=sensitivity(w,t['obs'][::4],net,D)
            mu=np.zeros(D);top=mu.copy();d=mu.copy();pc=mu.copy()
            cov=np.eye(D)*c['scale']**2
            rng=np.random.default_rng(3331)
            for it in (0,1):
                z=population(rng,8,it,mu,cov,top,d,c,mat)
                samples=list(pool.map(wf.packet,[(0,225,net(x)) for x in z]))
                self.assertTrue(all(r['split']=='train' for r,y in samples))
                mu,cov,pc,top,d,diag=adapt_population(z,samples,mu,cov,pc,c,it)
                self.assertGreater(np.linalg.eigvalsh(cov).min(),0.)
                self.assertTrue(np.isfinite(diag['likelihood']).all())
                v=ranked(samples,c,4)
                self.assertIn('safe',json.loads(jsonstr(v)))
                self.assertTrue(np.isfinite(grade(samples,c)))
if __name__=='__main__':unittest.main()
