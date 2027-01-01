from host_gate import require_worker
require_worker()
import unittest
from stride_search import *
class SearchTests(unittest.TestCase):
    def test_stride(self):
        w=weights(T/'latest.npz')
        a,b=sweep((0,250,w,True));self.assertEqual(a['nsub'],6000);self.assertTrue(a['ok'])
        r=simulate(2,0,seconds=5,split='train')
        self.assertAlmostEqual(a['speed']*5,r['forward_m'],places=12)
        self.assertEqual(b['obs'].shape,(250,67))
        m,stats=directions(w,5,[b]);self.assertEqual(m.shape,(129,2,5))
        w0=project(w,m,np.zeros((5,2)),[2,9])
        for x,y in zip(w,w0,strict=True):np.testing.assert_array_equal(x,y)
        z=np.ones((5,2))*.06
        w1=project(w,m,z,[2,9])
        for x,y in zip(w[:4],w1[:4],strict=True):np.testing.assert_array_equal(x,y)
        changed=np.flatnonzero((w1[4]!=w[4]).any(1))
        np.testing.assert_array_equal(changed,[2,9,15,22])
        self.assertEqual(sweep((0,250,w0,False))['speed'],a['speed'])
        with self.assertRaises(AssertionError):sweep((26,250,w,False))
        with self.assertRaises(AssertionError):project(w,m,z*np.nan,[2,9])
    def test_survival(self):
        r=dict(ok=False,steps=40,limit=250,clearance=-.00001)
        self.assertGreater(metric(r,np.ones(7)),40)
        self.assertEqual(credible([r]),0)
    def test_no_phase_inference(self):
        spec=plan(10,T/'latest.npz',list(range(15)),[16,17],0)
        self.assertEqual((spec['trainable'],spec['mode'],spec['split']),('human','bare','train'))
        self.assertEqual(len(spec['normal']),len(set(spec['normal'])))
if __name__=='__main__':unittest.main()
