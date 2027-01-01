from host_gate import require_worker
require_worker()
import unittest
import axis_run as service
from axis_study import *
class CoupledAxes(unittest.TestCase):
    def test_virtual_work(self):
        e=sim();restore(e,0)
        w=weights(T/'latest.npz');f=load()[1].actor
        for i in range(38):
            checked_step(e,f(w,obs(e)))
            r=axis.proof(e.d)
            self.assertLess(r['force'],1.e-7);self.assertLess(r['projection'],1.e-7)
            self.assertGreater(np.max(np.abs(r['reduced']-r['uncoupled'])),1.)
    def test_bounds(self):
        rng=np.random.default_rng(361)
        J=rng.normal(size=(13,2,4,13))*15
        x=rng.uniform(size=(13,2,13));x[:,0,0:2]=0.;x[:,1,0:2]=1.
        y=rng.normal(size=(13,2,4))*4.
        d=inverse(J,x,y)
        self.assertTrue(np.min(x+d)>=-1.e-10 and np.max(x+d)<=1+1.e-10)
        np.testing.assert_array_equal(d[:,:,:2],0)
        np.testing.assert_array_equal(inverse(J,x,np.zeros_like(y)),0)
    def test_training(self):
        service.setup_axes()
        self.assertIs(service.s.recipe,service.recipe_axes)
        self.assertIs(service.opt.optimize,study_axes)
        v=read('queue/stride.json');p=T/'latest.npz';w=weights(p)
        c=plan_axes(p,v,0,341);axes_rules(c)
        for changes in [dict(operator='modified'),dict(mode='active'),dict(split='dev'),dict(trainable='device'),dict(groups=[])]:
            with self.assertRaises(AssertionError):axes_rules(dict(c,**changes))
        with self.assertRaises(ValueError):bank('formal')
        with self.assertRaises(ValueError):allow('A2')
        rng=np.random.default_rng(114);mu=np.zeros(16);cov=np.eye(16)*.01
        with concurrent.futures.ProcessPoolExecutor(2,mp_context=multiprocessing.get_context('fork'),initializer=init_worker) as pool:
            vals=list(pool.map(cohort._original_sweep,[(i,350,w,True) for i in (0,1,2)]))
            seq=[t for r,t in vals if r['ok']]
            beta,stats=fit_axes(w,c['knots'],seq,c['regularization'])
            def net(x):return cohort.tb.actor(w,beta,x)
            for a,b in zip(net(mu),w,strict=True):np.testing.assert_array_equal(a,b)
            M=cohort.sensitivity(w,seq[0]['obs'][::3],net,len(mu))
            z=generation(rng,24,0,mu,cov,mu,mu,c,M)
            y=list(pool.map(cohort.wf.packet,[(0,225,net(x)) for x in z[:8]]))
            self.assertTrue(all(r['split']=='train' for r,t in y))
            info=cohort.adapt_population(z[:8],y,mu,cov,mu,c,0)
            self.assertTrue(np.all(np.isfinite(info[0])))
            self.assertEqual(len(json.loads(jsonstr(stats))['actions']),16)
if __name__=='__main__':unittest.main()
