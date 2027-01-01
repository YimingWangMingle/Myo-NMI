from host_gate import require_worker
require_worker()
import unittest
import wave_run as f
from wave_fit import *
class Wave(unittest.TestCase):
    def test_damping(self):
        rng=np.random.default_rng(173)
        z=rng.standard_normal((24,7));M=rng.standard_normal((7,80));y=(z-.1)@M
        d,g=inverse_fit(z,y,.04,.9)
        self.assertLessEqual(np.linalg.norm(d),.90000001)
        self.assertGreater(g,0)
        self.assertLess(np.linalg.norm((z[0]+d-.1)@M),np.linalg.norm(y[0]))
        np.testing.assert_array_equal(inverse_fit(z[:3],y[:3],.2,.45)[0],np.zeros(7))
    def test_side(self):
        v=np.zeros(816);v[303]=1;v[303+404]=-1
        s=residual(v,np.ones(7))
        self.assertGreater(np.linalg.norm(s),0);self.assertEqual(s[303],-s[707])
        self.assertTrue(np.all(residual(-v,np.ones(7))==-s))
    def test_simulation(self):
        f.enable_wave()
        self.assertIs(f.opt.optimize,f.solve)
        w=weights(T/'latest.npz')
        with concurrent.futures.ProcessPoolExecutor(2,mp_context=multiprocessing.get_context('fork')) as ex:
            r,v=ex.submit(packet,(0,270,w)).result()
            a=ex.submit(_original_sweep_check,(0,270,w,False)).result()
            self.assertTrue(r['ok'])
            self.assertEqual(r['speed'],a['speed'])
            self.assertEqual(v.shape,(816,))
            with self.assertRaises(AssertionError):packet((26,100,w))
            long,y=ex.submit(packet,(1,500,w)).result()
            if long['ok']:self.assertEqual(y.shape,(816,))
            data=[(r,v),(long,y)]*6;params=np.random.default_rng(18).normal(size=(6,15))
            loss,idx,delta,d=one_step(params,data,dict(weights=[1.]*7,population=6,replicas=2,damping=.4,scale=.1))
            self.assertTrue(np.all(np.isfinite(loss)))
            self.assertTrue(np.all(np.isfinite(delta)))
    def test_permissions(self):
        with self.assertRaises(ValueError):allow('A2')
        with self.assertRaises(ValueError):bank('test')
        with self.assertRaises(ValueError):allow('R2_gait','exo')
def _original_sweep_check(x):return f.wave._original_sweep(x)
if __name__=='__main__':unittest.main()
