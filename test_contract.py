"""Numerical tests of the simulator boundary, state restore and safety layer."""
import unittest
import numpy as np
from walker import Walker, forward, mj, capacity
from hippo_probe import gaps_mm


class Contract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.w = Walker()

    def setUp(self):
        self.w.reset(10)

    def test_actor_and_restore(self):
        w = self.w
        self.assertEqual(w.obs().shape,(65,))
        self.assertEqual(w.device((1.,1.)).shape,(6,))
        for _ in range(12):
            np.testing.assert_allclose(forward(w.human,w.obs()),w.h.raw_action(w.obs()),atol=1e-6)
            self.assertFalse(w.step())
        s,h,x = w.save(),w.hist.copy(),w.obs()
        w.step()
        y = w.save()
        w.reset(state=s,history=h)
        np.testing.assert_array_equal(w.obs(),x)
        w.step()
        np.testing.assert_allclose(w.save(),y,atol=1e-11)

    def test_interval(self):
        w = self.w
        w.k = 0
        trace = np.zeros((24,42))
        d2 = mj.MjData(w.m)
        mj.mj_setState(w.m,d2,w.save(),mj.mjtState.mjSTATE_INTEGRATION)
        d2.ctrl[:26] = .5+.5*w.h.raw_action(w.obs())
        w.step(trace=trace)
        peaks = np.zeros(2)
        for i in range(24):
            mj.mj_step(w.m,d2)
            gaps = gaps_mm(w.m,d2)
            np.testing.assert_allclose(trace[i,2:4],[gaps['r'],gaps['l']],atol=1e-9)
            peaks = np.maximum(peaks,trace[i,2:4])
        mj.mj_forward(w.m,d2)
        np.testing.assert_allclose(w.d.qpos,d2.qpos,atol=1e-10)
        g = gaps_mm(w.m,d2)
        np.testing.assert_allclose(w.out[1:3],np.maximum(peaks,[g['r'],g['l']]),atol=1e-9)
        self.assertEqual(w.n,24)

    def test_torque_and_capacity(self):
        w = self.w
        w.scale.set(capacity(55,90))
        np.testing.assert_allclose(w.scale.ratios(),[[.98,.98],[.95,.95]])
        last = np.zeros(2)
        for i in range(40):
            action = np.array([3.,-3.])*(-1 if i==20 else 1)
            if w.step(exo=action):
                self.fail('early fall on motor test')
            self.assertLessEqual(np.max(abs(w.hist-last)),.6400001)
            self.assertLessEqual(np.max(abs(w.hist)),min(4.,4*i/50)+1e-6)
            np.testing.assert_allclose(w.out[3:5],w.hist,atol=1e-9)
            last = w.hist.copy()
        self.assertGreater(np.max(abs(last)),.1)
        w.reset()
        np.testing.assert_array_equal(w.scale.ratios(),np.ones((2,2)))
        self.assertTrue(np.all(w.hist==0.))

if __name__=='__main__':
    unittest.main()
