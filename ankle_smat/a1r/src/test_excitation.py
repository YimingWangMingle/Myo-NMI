from host_gate import require_worker
require_worker()
import unittest
import finite_run as ctl
import excitation as fx
from contact_fit import *
class FiniteChanges(unittest.TestCase):
    def test_command(self):
        z=np.array([-5.,-.7,0.,.7,5.])
        np.testing.assert_array_equal(fx.logit_change(z,np.zeros_like(z)),0.)
        for t in (-1,1):
            d=fx.logit_change(z,t*.22)
            self.assertTrue(np.all(d*t>=0) and np.max(abs(d))<=4.)
            np.testing.assert_allclose(np.tanh(z[1:4]+d[1:4])-np.tanh(z[1:4]),t*.22)
        self.assertLess(fx.logit_change(z,-.25)[-1],-3.)
    def test_projection(self):
        ctl.configure_finite()
        self.assertIs(ctl.s.recipe,ctl.recipe_finite)
        self.assertIs(ctl.opt.optimize,fx.search_finite)
        self.assertIs(fx.base.response_direction,fx.fit_directions)
        self.assertIs(fx.base.tempo.policy,fx.project_finite)
        w=weights(T/'latest.npz')
        v=dict(normal=list(range(60)),hard=list(range(60,72)))
        with concurrent.futures.ProcessPoolExecutor(2,mp_context=multiprocessing.get_context('fork')) as pool:
            r,t=pool.submit(wf._original_sweep,(0,335,w,True)).result()
            self.assertTrue(r['ok'] and r['split']=='train')
            for j in range(3):
                c=fx.spec(T/'latest.npz',v,j,1234)
                self.assertEqual(c['split'],'train')
                self.assertEqual(c['trainable'],'human')
                k=c['knots'];groups=c['groups'];dim=len(groups)*k
                beta,d=fx.fit_directions(w,k,[t])
                self.assertGreater(d['observations'],128)
                self.assertEqual(beta.shape,(dim,26,129))
                def net(z):return tempo.policy(w,beta,z,groups)
                mat=sensitivity(w,t['obs'][::3],net,dim)
                self.assertGreater(np.linalg.eigvalsh(mat).min(),0.)
                for a,b in zip(net(np.zeros(dim)),w,strict=True):np.testing.assert_array_equal(a,b)
                m=net(np.eye(dim)[0])
                for a,b in zip(m[:4],w[:4],strict=True):np.testing.assert_array_equal(a,b)
                self.assertFalse(np.array_equal(w[-2],m[-2]))
                r,y=pool.submit(wf.packet,(0,255,m)).result()
                self.assertTrue(r['split']=='train' and (not r['ok'] or len(y)==816))
            with self.assertRaises(AssertionError):fx.search_finite(None,None,dict(c,finite='tampered'))
        self.assertEqual(ctl.champion([],dict(balanced='hold'),1,True),'hold')
        with self.assertRaises(ValueError):allow('A2')
        with self.assertRaises(ValueError):bank('formal')
        with self.assertRaises(ValueError):allow('R2_gait','device','bare')
if __name__=='__main__':unittest.main()
