from host_gate import require_worker
require_worker()
import unittest
from response_run import *
class MechanicsTests(unittest.TestCase):
    def test_moments(self):
        from moments import groups
        e=lr.sim();lr.restore(e,0);w=weights(T/'latest.npz')
        lr.checked_step(e,load()[1].actor(w,obs(e)))
        a=groups(e.m,e.d);self.assertEqual(a.shape,(2,7))
    def test_feature_equivalence(self):
        w=weights(T/'latest.npz')
        x,t=lr.response_sweep((0,280,w,True))
        p=lr.response_sweep((0,280,w,False))
        self.assertTrue(p['ok'])
        for field in ['speed','clearance','hash','repeated','err','steps']:np.testing.assert_array_equal(x[field],p[field])
        self.assertEqual(len(p['load']),6)
        a,info=lr.response_direction(w,7,[t])
        v=lr.response_project(w,a,np.zeros((7,2)),[8,9])
        for i in range(6):np.testing.assert_array_equal(w[i],v[i])
        cost=lr.response_metric(p,np.ones(7))
        self.assertTrue(np.isfinite(cost))
        self.assertGreater(cost,lr._original_metric(p,np.ones(7)))
    def test_probes_are_separate(self):
        v=dict(normal=list(range(60)),hard=list(range(60,72)))
        spec=risk_spec(T/'latest.npz',7134,v,1)
        a=spec['normal'];b=spec['hard']
        self.assertTrue(set(a[-6:])<=set(v['normal']))
        self.assertTrue(set(b)<=set(v['hard']))
        self.assertFalse(set(a)&set(b))
        self.assertEqual(len(set(a)),len(a))
        with self.assertRaises(AssertionError):receipt('rejected')
    def test_dispatch(self):
        enable_response()
        self.assertIs(s.recipe,proposal_response)
        self.assertIs(opt.sweep,lr.response_sweep)
        self.assertIs(ppo.signature,response_signature)
        with self.assertRaises(ValueError):bank('formal')
if __name__=='__main__':unittest.main()
