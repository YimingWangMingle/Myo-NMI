"""Exercise identical state replay and actual reset coverage without optimization."""
from coverage_study import *
import unittest
class Tests(unittest.TestCase):
    def cfg(self,factors):
        return configuration(dict(mode='bare',seed=5601,repairs=factors))
    def test_first_pass(self):
        c=self.cfg(['stratify'])
        e=Coverage('bare');ids=[]
        for lane in range(8):
            e.lane=lane;e.seen=[];e.lengths=[];e.resets=0
            e.rng=np.random.default_rng([5601,lane])
            for _ in range(12):e.reset(c,90)
            ids+=e.seen
            self.assertEqual(set(e.lengths),{90})
        self.assertEqual(sorted(ids),list(range(96)))
        a=(bank('train')['fraction'][c['order']]*6).astype(int)
        np.testing.assert_array_equal(a,np.tile(np.arange(6),16))
    def test_schedule(self):
        c=self.cfg(['revisit'])
        e=Coverage('bare');e.lane=1;e.seen=[];e.lengths=[];e.resets=0
        e.rng=np.random.default_rng([5601,1])
        for i in range(15):
            e.reset(c,90)
            self.assertEqual(e.limit,HZ*([5]*12+[30]*2+[90])[i])
    def test_resume(self):
        c=self.cfg(['saturation','revisit','stratify'])
        w=actor_weights(A0/'checkpoints/human.npz')
        e=Coverage('bare')
        task=(0,c,w,np.full(26,.015,np.float32),None,90)
        r=e.collect(task)
        task=(*task[:4],r[-1],90)
        a=e.collect(copy.deepcopy(task));b=Coverage('bare').collect(copy.deepcopy(task))
        np.testing.assert_array_equal(a[4],b[4]);np.testing.assert_array_equal(a[-1]['state'],b[-1]['state'])
        self.assertEqual(a[-1]['local']['seen'],b[-1]['local']['seen'])
        self.assertEqual(a[-1]['local']['lengths'],b[-1]['local']['lengths'])
        self.assertGreaterEqual(len(b[-1]['local']['seen']),5)
if __name__=='__main__':unittest.main(verbosity=2)
