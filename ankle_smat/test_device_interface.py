"""Offline contract tests only. A0 actions are never sent to a live controller here."""
from device_interface import *
from trials import environment,host,bank
import unittest
class InterfaceTests(unittest.TestCase):
    def test_bounds(self):
        self.assertEqual(len(CHANNELS)*2,P['A2']['inputs'])
        y=np.zeros(12)
        y[10:]=[.85,.75]
        r=protect([103.,-3.],y,Envelope(24.,40.))
        np.testing.assert_array_equal(r['command_N'],[100,35])
        np.testing.assert_array_equal(r['slew'],[False,True])
        np.testing.assert_array_equal(r['clamp'],[True,True])
        self.assertFalse(r['fault'])
        y[8]=1.
        r=protect([100,75],y,Envelope(24.,40.))
        self.assertFalse(r['affected'].any())
        self.assertTrue(r['measured_at_cap'][0])
        self.assertTrue(r['request_at_cap'][0])
        self.assertEqual(r['raw_N'][0],100.)
    def test_faults(self):
        x=np.zeros(12)
        x[10:]=.5
        for i in range(12):
            y=x.copy();y[i]=np.nan
            r=protect([42,42],y,Envelope(24.,40.))
            self.assertTrue(r['fault'])
            self.assertTrue(np.all(np.isfinite(r['command_N'])))
            self.assertTrue(np.all(r['command_N']==(0 if i>9 else 10)))
            self.assertRaises(ValueError,normalize,y)
        self.assertTrue(protect([np.nan,1],x,Envelope(24.,40.))['fault'])
        for val in RANGE:
            x[0]=val;self.assertTrue(valid(x))
        x[0]=.35;self.assertFalse(valid(x))
        self.assertRaises(ValueError,protect,[1,2,3],x,Envelope(24.,40.))
    def test_replay_alignment(self):
        p=A0/'trajectories/phase-09.npz'
        with np.load(p) as z:
            s=z['ankle_state'];q=z['qpos'];v=z['qvel'];k=z['phys_index'].astype(int)
            act=z['command_N'];force=z['physics'][k[1:]-1,:,7]
            obs=z['obs'];foot=obs[:,60:64].reshape(-1,2,2).sum(1)
        # Trial.exo_observation casts to float32 before logging as float64.
        np.testing.assert_array_equal(s[:,:2],q[:,[12,29]].astype(np.float32))
        np.testing.assert_array_equal(s[:,2:4],v[:,[12,29]].astype(np.float32))
        np.testing.assert_allclose(s[:,4:6],foot,rtol=2.e-7,atol=2.e-7)
        np.testing.assert_array_equal(s[1:,8:10],(force/CAP).astype(np.float32))
        np.testing.assert_array_equal(s[1:,10:],(act[:-1]/CAP).astype(np.float32))
        np.testing.assert_array_equal(s[0,6:],np.zeros(6))
        good=[normalize(a) for a in s if valid(a)]
        self.assertGreater(len(good),100)
        self.assertTrue(np.max(abs(np.array(good)))<=1.)
    def test_reset(self):
        b=bank('train')
        e=environment('passive',b)
        self.assertEqual(rates(e),Envelope(24.,40.))
        for n in range(96):
            e.reset(n)
            s=e.exo_observation()
            self.assertEqual(len(s),12)
            np.testing.assert_array_equal(s[6:],np.zeros(6))
            if valid(s):self.assertTrue(np.isfinite(normalize(s)).all())
        with self.assertRaises(ValueError):rates(environment('bare',b))
    def test_closed(self):
        from unittest.mock import patch
        with patch('device_interface.read',return_value={'eligible_for_release_audit':False}):
            self.assertRaises(RuntimeError,frozen_inputs)
        with patch('device_interface.read',side_effect=[{'eligible_for_release_audit':True},{'frozen_verified':False}]):
            self.assertRaises(RuntimeError,frozen_inputs)
if __name__=='__main__':unittest.main(verbosity=2)
