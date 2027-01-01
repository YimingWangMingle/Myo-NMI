from host_gate import require_worker
require_worker()
import unittest
from balance_run import *
class Reserve(unittest.TestCase):
    def test_equivalence(self):
        w=weights(T/'latest.npz')
        coeff=np.ones((129,2,7),dtype=float)*.001
        z=np.zeros((7,6));v=rs.shift(w,coeff,z)
        for a,b in zip(w,v,strict=True):np.testing.assert_array_equal(a,b)
        a=rs.early((0,v,100));b=rs.sweep((0,100,w,False))
        for k in ['clearance','i','steps','nsub','speed','drift','fall']:self.assertEqual(a[k],b[k])
        z[1,0]=.25;u=rs.shift(w,coeff,z)
        np.testing.assert_array_equal(np.flatnonzero((w[4]!=u[4]).any(1)),[10,23])
        with self.assertRaises(AssertionError):rs.early((26,w,50))
    def test_retention(self):
        v=dict(normal=list(range(70)),hard=[72,74])
        spec=rs.plan_reserve(T/'latest.npz',v,345,0)
        self.assertFalse(set(spec['normal'][:-10])&set(spec['normal'][-10:]))
        self.assertEqual(spec['mode'],'bare')
        self.assertEqual(spec['split'],'train')
        self.assertEqual(spec['trainable'],'human')
    def test_rejection(self):
        a=dict(ok=False,steps=35,limit=100,clearance=.002)
        self.assertGreater(rs.penalty(dict(a,clearance=-.001)),rs.penalty(a))
        self.assertGreater(rs.penalty(dict(a,steps=5)),rs.penalty(a))
    def test_dispatch(self):
        enable()
        self.assertIs(s.recipe,recipe_next)
        self.assertIs(opt.optimize,optimize)
        self.assertIs(ppo.signature,combined)
        self.assertIn('reserve.py',combined())
        with self.assertRaises(ValueError):allow('A2')
if __name__=='__main__':unittest.main()
