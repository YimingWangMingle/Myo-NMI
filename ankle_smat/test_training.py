"""Regression checks using local recorded traces and synthetic boundary inputs only."""
from human_train import *
from paired import windows,match,result,SEEDS,bootstrap
from cohort import clean_bank
import unittest
class A1Protocol(unittest.TestCase):
    def test_return(self):
        n=(LANES,W['horizon']);u=np.zeros(n);v=np.ones(n);end=np.zeros(n);falls=np.zeros(n)
        end[:,5]=1;end[:,10]=1;falls[:,5]=1
        reward=np.zeros(n);reward[-1,11]=8
        a=gae(reward,u,v,end,falls)
        np.testing.assert_allclose(a[:,5],0);np.testing.assert_allclose(a[:,10],.99)
        np.testing.assert_allclose(a[0],a[1]);np.testing.assert_allclose(a[:,4],.99)
        self.assertTrue(a[-1,11]>a[0,11])
    def test_h1(self):
        h,_=host();b,w=h.inputs()
        e=environment('bare',b);e.reset(1);x=e.observe()
        np.testing.assert_allclose(h.actor(w,x),h.actor(actor_weights(A0/'checkpoints/human.npz'),x),atol=0,rtol=0)
        self.assertEqual(x[64],1.25)
        self.assertEqual(e.m.ntendon,26);self.assertEqual(e.m.nmesh,31)
        np.testing.assert_array_equal(e.m.actuator_gaintype,np.repeat(mj.mjtGain.mjGAIN_MUSCLE,26))
        self.assertEqual(len(set(e.m.actuator_trnid[:,0])),26)
    def test_starts(self):
        b=clean_bank();z=b['state'][:,1+host()[0].HUMAN[[12,29]]]
        self.assertEqual(z.shape,(24,2));self.assertTrue(((z>=-1.134)&(z<=.349)).all())
        for m in ('bare','mass','passive'):
            e=environment(m,b)
            for i in range(24):
                e.reset(i)
                np.testing.assert_array_equal(e.d.act,b['state'][i,129:155])
                np.testing.assert_array_equal(e.d.qpos[[12,29]],z[i])
    def test_resume(self):
        w=actor_weights(A0/'checkpoints/human.npz')
        c=config('bare',199)
        start=rollout((0,c,w,np.full(26,.015,dtype=np.float32),None,5))
        job=(0,c,w,np.full(26,.015,dtype=np.float32),start[-1],5)
        left,right=rollout(copy.deepcopy(job)),rollout(copy.deepcopy(job))
        for k in [1,2,3,4,5]:np.testing.assert_array_equal(left[k],right[k])
        np.testing.assert_array_equal(left[-1]['state'],right[-1]['state'])
    def test_activation(self):
        p,z=paths('passive',5)
        with np.load(z) as f:
            whole=windows(f,(0,90));early=windows(f,(0,20));late=windows(f,(20,90))
        self.assertAlmostEqual(whole['E'],read(p)['summary']['J_s_per_m'],9)
        self.assertAlmostEqual(whole['E']*whole['distance'],20*early['per_s']+70*late['per_s'],8)
        self.assertAlmostEqual(whole['distance'],early['distance']+late['distance'],6)
    def test_strata(self):
        rows=[dict(seed=s,source=i,init_hash=str(i),strict=True,fall=False,hard=False,
            window=dict(distance=81.,speed=.90,E=1.)) for s in SEEDS for i in range(24)]
        b=copy.deepcopy(rows)
        for it in b:it['window']['E']=.95;it['window']['speed']=.93
        a=result(b,rows,True)
        np.testing.assert_allclose(a['ci'],[5.,5.])
        self.assertEqual(a['status'],'pass')
        self.assertNotEqual(result(b,rows,False)['status'],'pass')
        self.assertEqual(result(rows,rows,True)['status'],'not established')
        for it in b[:15]:it['window']['speed']=.931
        self.assertEqual(result(b,rows,True)['status'],'insufficient pairs')
        with self.assertRaises(ValueError):result(b+b[:1],rows,True)
        with self.assertRaises(ValueError):match(b[0],rows[1])
    def test_duplicate_rollback(self):
        from dispatch import fresh_plan
        q=dict(mode='bare',source='s2',tried=[],repairs=[],jobs=[dict(mode='bare',init='s2',changed=v) for v in ([],['saturation'])],
               best={'bare':dict(id='s2',repairs=[])})
        m=dict(startup_falls=3,drift_errors=2,speed_errors=0,alternating_errors=5,contact_errors=3,hard=23,complete=21)
        self.assertTrue(fresh_plan(q,m))
        self.assertEqual(q['repairs'],['startup'])
        self.assertTrue(q['pending_change'])
        self.assertTrue(fresh_plan(q,m))
        for name in ['startup','drift','gait','optimization']:q['jobs'].append(dict(mode='bare',init='s2',changed=[name]))
        self.assertFalse(fresh_plan(q,m))
        self.assertTrue(q['needs_audit'])
    def test_no_stale_primary(self):
        self.assertEqual(read(STAGE/'configs/training.json')['signatures'],signature())
        self.assertEqual(W['aligned_steps'],math.ceil(W['steps_request']/BATCH)*BATCH)
        self.assertEqual(W['aligned_steps'],253952)
if __name__=='__main__':unittest.main(verbosity=2)
