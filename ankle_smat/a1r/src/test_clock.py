"""Clock feedback must be causal and leave the 50 Hz scoring events untouched."""
from host_gate import require_worker
require_worker()
from clock_response import *
import unittest
class Timing(unittest.TestCase):
    def test_events(self):
        for p in (46,55,64,78):
            d=dict(period=p,side=0,contact=100,tick=100+round(.24*p),split='train',ready=True)
            a=Phase(d,1.)
            f=np.zeros((160,2))
            f[np.arange(160)%p<p//2,1]=210.;f[np.arange(160)%p>=p//2,0]=210.
            for t,g in enumerate(f):a.sample(t,g)
            np.testing.assert_array_equal(np.argwhere(events(f)[1]),a.events)
            self.assertLessEqual(np.abs(np.diff(a.trace)).max(),.5500001)
            self.assertLessEqual(np.abs(a.trace).max(),p*.18+1.e-8)
            coef=np.random.default_rng(503).normal(0.,.3,(16,13))
            y=schedule(d,coef);b=Phase(d,0.)
            steps=[action(d,coef,b.sample(t,g),t,len(y)) for t,g in enumerate(f[:len(y)])]
            np.testing.assert_array_equal(y[:len(steps)],steps)
    def test_delay(self):
        d=dict(period=66,side=1,contact=100,tick=116,split='train',ready=True)
        a=Phase(d,.5);b=Phase(d,.5)
        for t in range(30):
            self.assertEqual(a.sample(t,np.zeros(2)),b.sample(t,np.zeros(2)))
        for t in range(30,30+a.required):
            self.assertEqual(a.sample(t,np.zeros(2)),b.sample(t,np.ones(2)*260))
        self.assertNotEqual(a.sample(t+1,np.zeros(2)),b.sample(t+1,np.zeros(2)))
        with self.assertRaises(AssertionError):Phase(d,-1.)
        with self.assertRaises(AssertionError):a.sample(99,np.zeros(2))
if __name__=='__main__':unittest.main()
