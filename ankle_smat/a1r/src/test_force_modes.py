"""Tests for force separation and phase sharing, on an enrolled worker only."""
from host_gate import require_worker
require_worker()
import unittest
from repeated_exchange import *
from force_modes import decompose,orthogonal
class ForceTest(unittest.TestCase):
    def test_motion(self):
        x=np.array([[1.,-1.],[1.,1.],[1.,0.],[0.,0.]])
        np.testing.assert_allclose(orthogonal(x)**2,[[0.,2.],[2.,0.],[.5,.5],[0.,0.]])
        with self.assertRaises(AssertionError):orthogonal(np.array([[0.,np.nan]]))
    def test_budget(self):
        f=np.zeros((360,2))
        f[np.arange(360)%60<37,0]=700.
        f[(np.arange(360)+30)%60<37,1]=700.
        q=np.ones((360,2,3));g=np.zeros((2,4,101))
        er,en,v,n=decompose(f,q,700.,g)
        np.testing.assert_allclose(np.sum(en,-1),np.sum(er**2,-1))
        self.assertGreaterEqual(min(n),2)
        self.assertGreater(len(v),100)
        with self.assertRaises(AssertionError):decompose(f*0.,q,700.,g)
    def test_mirror(self):
        d=dict(i=10,contact=3,tick=19,period=66,split='train',ready=True,side=0)
        z=proposal(np.random.default_rng(43),4,.04)[0]
        a=schedule(d,z);b=schedule(dict(d,side=1),z)
        np.testing.assert_array_equal(a[:,:13],b[:,13:])
        np.testing.assert_array_equal(a[6:-40,:13],a[39:-7,13:])
        np.testing.assert_array_equal(a[6:-73],a[72:-7])
        for opt in [dict(tick=2),dict(split='dev'),dict(ready=False),dict(period=0)]:
            with self.assertRaises(AssertionError):schedule(dict(d,**opt),z)
    def test_fit(self):
        z=proposal(np.random.default_rng(9),3,.12)
        w=np.eye(len(z))
        d=solve(np.ones(len(z)),z,list(w+1)+list(1-w))
        self.assertEqual(d.shape,(K,13))
        self.assertLess(np.sum(d*z.sum(0)),0.)
        np.testing.assert_array_equal(solve(np.zeros(3),z,[None]*24),np.zeros((K,13)))
if __name__=='__main__':unittest.main()
