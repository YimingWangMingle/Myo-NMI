"""PPO stance study checks, no policy updates or held-out trials."""
import unittest
from loading_study import *
class Check(unittest.TestCase):
    def test_events(self):
        force=np.array([[0.,25.],[22,22],[0,0],[24,0],[24,20],[0,20],[0,19],[0,22],[33,0],[22,0]])
        st=dict(on=force[0]>=20,count=np.zeros(2,int),last=np.zeros(2))
        seq=[track(st,f,i) for i,f in enumerate(force)]
        np.testing.assert_array_equal(np.array(seq),events(force)[1])
    def test_proposal(self):
        q=dict(mode='bare',best={'bare':dict(repairs=['support_knee'])})
        d={'support':{k:k in ('load_curve','half_stride') for k in LIMITS}}
        self.assertEqual(propose(q,d),'load_curve')
        q['loading_tested']['bare']=['load_curve','half_stride']
        self.assertIsNone(propose(q,d))
        self.assertRaises(ValueError,cfg,dict(mode='bare',seed=5601,repairs=['load_curve']*2))
    def test_equivalence(self):
        def recipe(keys):
            return cfg(dict(mode='bare',seed=5601,repairs=['saturation','impact','stratify']+keys))
        w=actor_weights(A0/'checkpoints/human.npz')
        cfg0=recipe([])
        task=(0,cfg0,w,np.full(26,.02,np.float32),None,5)
        lane=Loading('bare')
        base=Coverage('bare').collect(task)
        original=lane.collect(task)
        for i in [1,2,3,4,5]:
            np.testing.assert_array_equal(base[i],original[i])
        for key in set(LIMITS)-{'focus_starts'}:
            x=lane.collect((0,recipe([key]),*task[2:]))
            for i in [1,2,3]:np.testing.assert_array_equal(x[i],base[i])
            np.testing.assert_array_equal(x[4][:,[0,2,3,4]],base[4][:,[0,2,3,4]])
            np.testing.assert_array_equal(x[-1]['state'],base[-1]['state'])
            mask=dict(swing_braking=5,support_knee=5,load_curve=6,half_stride=6,ankle_excitation=10)[key]
            delta=x[5]-base[5]
            self.assertLess(delta[mask],0.)
            self.assertEqual(np.count_nonzero(delta),1)
            self.assertTrue(np.all(x[4][:,1]<=base[4][:,1]))
    def test_focus(self):
        import focus
        rows=[[dict(index=i,init_hash=i,train_only=True,selection=False,mode='bare',elapsed_s=2.,
            fall=i<10,initial_over=i==0) for i in range(96)] for _ in range(3)]
        rows[2][1]['fall']=False
        self.assertEqual(focus.repeated_failures(rows),list(range(2,10)))
        rows[2][5]['selection']=True
        self.assertRaises(ValueError,focus.repeated_failures,rows)
        c=cfg(dict(mode='bare',seed=5601,repairs=['stratify','revisit']))
        c['focus_order']=[0,2,3,14,20,21,37]
        e=Loading('bare')
        ordinary=[]
        for lane in range(8):
            e.lane=lane;e.resets=0;e.seen=[];e.lengths=[];e.rng=np.random.default_rng([771,lane])
            for t in range(24):
                e.reset(c,90)
                if (t+lane)%2:ordinary.append(e.i)
                else:self.assertIn(e.i,c['focus_order'])
        self.assertEqual(sorted(ordinary),list(range(96)))
    def test_restore(self):
        c=cfg(dict(mode='bare',seed=5601,repairs=['revisit']+[k for k in LIMITS if k!='focus_starts']))
        w=actor_weights(A0/'checkpoints/human.npz')
        task=(2,c,w,np.full(26,.012,np.float32),None,5)
        e=Loading('bare')
        state=e.collect(task)[-1]
        reentry=(*task[:4],state,5)
        lhs=e.collect(copy.deepcopy(reentry))
        rhs=Loading('bare').collect(copy.deepcopy(reentry))
        for i in [1,2,3,4,5]:np.testing.assert_array_equal(lhs[i],rhs[i])
        np.testing.assert_array_equal(lhs[-1]['state'],rhs[-1]['state'])
        for name in ('previous','on','last','count'):
            np.testing.assert_array_equal(lhs[-1]['local']['timing'][name],rhs[-1]['local']['timing'][name])
if __name__=='__main__':unittest.main(verbosity=2)
