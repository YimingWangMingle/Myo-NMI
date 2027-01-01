from host_gate import require_worker
require_worker()
import unittest
from landing import trial
from supervisor import *
from wear import verify_course,build_course,require
class Mechanics(unittest.TestCase):
    def test_course(self):
        a=verify_course()
        self.assertEqual(len(a),4)
        with self.assertRaises(ValueError):build_course(.65)
        self.assertFalse(Path('queue/after-passive.json').exists())
    def test_no_wear_admission(self):
        with self.assertRaises(FileNotFoundError):require('bare')
    def test_untouched_passive(self):
        e=make('passive','train');e.reset(1)
        for _ in range(24):force_step(e,'14',np.zeros(2))
        self.assertTrue(np.isfinite(e.d.qpos).all())
        with self.assertRaises(AssertionError):force_step(e,'14',np.ones(2))
    def test_contact_repeat(self):
        p=((0,0,47),np.zeros((4,12)),T/'latest.npz',74,None)
        r=trial(p);s=trial(p)
        self.assertEqual(r['loss'],s['loss'])
        self.assertEqual(r['ticks'],36)
        self.assertFalse(r['valid'])
    def test_only_reward_changes(self):
        c=proposal('R2_gait','bare','gait',123,T/'latest.pt',[4],[],'test','test')
        def run_arm(params):
            x=CycleLane('bare')
            return x.collect((1,dict(c,intervention=params),weights(T/'latest.npz'),np.full(26,.012,dtype='f'),None,90))
        a=run_arm({});b=run_arm({'cycle':1.,'pre':.75})
        for k in (1,2,3):np.testing.assert_array_equal(a[k],b[k])
        np.testing.assert_array_equal(a[-1]['state'],b[-1]['state'])
        self.assertGreater(float(a[4][:,1].sum()),float(b[4][:,1].sum()))
if __name__=='__main__':unittest.main()
