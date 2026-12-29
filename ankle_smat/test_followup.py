"""Compare an identical training rollout under original and post-audit reward terms."""
from followup import *
import unittest
class Checks(unittest.TestCase):
    def test_replay(self):
        c=config('bare',5601)
        weights=actor_weights(A0/'checkpoints/human.npz')
        z=(0,c,weights,np.full(26,.015,np.float32),None,5)
        base=Lane('bare').collect(z)
        lane=FollowupLane('bare')
        unmodified=lane.collect(z)
        for i in (1,2,3,4,5):
            np.testing.assert_array_equal(base[i],unmodified[i])
        for name in HYPOTHESES:
            cfg=training_config(dict(mode='bare',seed=5601,repairs=[name]))
            out=lane.collect((z[0],cfg,*z[2:]))
            for i in (1,2,3):np.testing.assert_array_equal(base[i],out[i])
            np.testing.assert_array_equal(base[4][:,[0,2,3,4]],out[4][:,[0,2,3,4]])
            np.testing.assert_array_equal(base[-1]['state'],out[-1]['state'])
            self.assertTrue(np.all(out[4][:,1]<=base[4][:,1]+1.e-7))
            diff=out[5]-base[5]
            mask={'anticipation':10,'impact':6,'period':5,'recontact':6}[name]
            np.testing.assert_array_equal(np.delete(diff,mask),np.zeros(len(diff)-1))
            if name!='recontact':self.assertLess(diff[mask],0.)
    def test_interval(self):
        e=FollowupLane('bare')
        e.rng=np.random.default_rng(21)
        e.c=training_config(dict(mode='bare',seed=5601,repairs=['recontact']))
        e.reset(e.c,5);e.e.tick=12
        load=e.e.d.sensordata[e.e.si].reshape(2,2).sum(0)
        leg=np.argmax(load)
        self.assertGreater(load[leg],20)
        e.contact[leg]=False;e.counter[leg]=1;e.anchor[leg]=1
        before=e.snapshot()
        one=e.reward(0.)
        e.restore(before)
        e.c=config('bare',5601)
        orig=e.reward(0.)
        self.assertAlmostEqual(orig[6]-one[6],RULES['recontact']['weight'])
    def test_recipes(self):
        x=training_config(dict(mode='passive',seed=5601,repairs=['saturation','period']))
        self.assertEqual(x['rom'],8)
        self.assertEqual(x['special'],['period'])
        self.assertEqual(x['steps'],253952)
        with self.assertRaises(AssertionError):training_config(dict(mode='bare',seed=5601,repairs=['period','period']))
if __name__=='__main__':unittest.main(verbosity=2)
