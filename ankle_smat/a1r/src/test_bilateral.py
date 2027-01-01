from host_gate import require_worker
require_worker()
import unittest
import bilateral_run as f
from paired_risk import *
class Bilateral(unittest.TestCase):
    def test_order(self):
        check_order()
        x=np.arange(67,dtype=np.float32)
        y=reflect(x);np.testing.assert_array_equal(reflect(y),x)
        np.testing.assert_array_equal(y[:8],[1,0,-3,-2,5,4,-7,-6])
        np.testing.assert_array_equal(y[60:],[61,60,63,62,64,-65,-66])
        np.testing.assert_array_equal(y[34:47],x[47:60])
        self.assertEqual(y[33],-33.)
    def test_targets(self):
        f.configure_pair()
        self.assertIs(f.s.recipe,f.next_trial);self.assertIs(base.regress,supervised)
        w=weights(T/'latest.npz')
        with concurrent.futures.ProcessPoolExecutor(2,mp_context=multiprocessing.get_context('fork')) as ex:
            data=list(ex.map(collect_prefix,[(i,w,135) for i in [0,1,2,3,4,5,6,53]]))
        prev=[arr(x) for r,x,q in data]
        beta,m=supervised(w,data,4,36.)
        self.assertEqual(beta.shape,(129,2,4))
        self.assertTrue(np.isfinite(beta).all())
        self.assertEqual(m['frames'],sum(r['steps'] for r,x,q in data))
        self.assertEqual(m['reflected_physical_frames'],0)
        self.assertEqual([arr(x) for r,x,q in data],prev)
        self.assertGreater(m['coverage'][0]['rare'],0)
        self.assertEqual(m['coverage'][0]['rare'],m['coverage'][1]['reflected'])
        u=project_risk(w,beta,np.zeros((4,4)))
        for a,b in zip(w,u,strict=True):np.testing.assert_array_equal(a,b)
        data[0][0]['split']='dev'
        with self.assertRaises(AssertionError):supervised(w,data,4,36.)
    def test_guard(self):
        with self.assertRaises(ValueError):allow('A2')
        with self.assertRaises(ValueError):bank('formal')
        with self.assertRaises(ValueError):allow('R1_recovery','device')
if __name__=='__main__':unittest.main()
