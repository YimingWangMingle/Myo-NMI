from host_gate import require_worker
require_worker()
import unittest
import stability as m
from stability import *
class StartWindows(unittest.TestCase):
    def test_coverage(self):
        for i in range(4):
            x=pattern(i)
            self.assertEqual(len(x['episode_s']),8)
            self.assertEqual((x['rollout'],x['horizon'],x['epochs']),(4096,512,8))
            self.assertGreaterEqual(x['episode_s'].count(90),2)
            self.assertEqual(x['episode_s'].count(5),[2,3,1,4][i])
    def test_restore(self):
        setup_practice();self.assertIs(block.PPO,PracticePPO)
        w=weights(T/'latest.npz');v=read(Q/'smoke.json')
        c=proposal('R1_recovery','bare','gait',5291,T/'latest.pt',v['legal'],[9,14,53],'test','short episode replay')
        c.update(practice=pattern(0),intervention={})
        lane=Practice('bare');std=np.full(26,.025,dtype='f')
        a=lane.collect((0,c,w,std,None,90));self.assertEqual(len(a[1]),512)
        self.assertGreaterEqual(len(a[6]),2)
        self.assertTrue(all(k[1]<=250 and k[0] in c['legal'] for k in a[6]))
        b=lane.collect((0,c,w,std,a[-1],90))
        d=Practice('bare').collect((0,c,w,std,a[-1],90))
        for k in (1,2,3,4):np.testing.assert_array_equal(b[k],d[k])
        e=lane.collect((7,c,w,std,None,90))
        self.assertEqual(e[-1]['local']['limit'],4500)
        self.assertEqual(b[-1]['local']['limit'],250)
    def test_guard(self):
        with self.assertRaises(ValueError):allow('A2')
        with self.assertRaises(ValueError):bank('test')
        with self.assertRaises(ValueError):allow('R1_recovery','device')
if __name__=='__main__':unittest.main()
