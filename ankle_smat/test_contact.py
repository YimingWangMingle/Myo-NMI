import unittest
from contact_study import *
class Test(unittest.TestCase):
    def test_direction(self):
        low=np.array([.03,.04]);high=low+.1
        flex=np.array([18.,17.]);locked=flex-18.
        vel=np.array([-120.,-20.]);on=np.array([.8,.9])
        for key in CONTACT:
            self.assertGreater(penalty_at(key,low,high,locked,vel,on),0.)
            self.assertEqual(penalty_at(key,high,low,flex,vel,on),0.)
            self.assertEqual(penalty_at(key,low,low,locked,-vel,on),0.)
    def test_three(self):
        q=dict(mode='bare',next_id=1,contact_first=1,contact_tested=[],stalls=0,
               best=dict(bare=dict(id='chosen',repairs=['startup'])),jobs=[])
        e=dict(valid={k:True for k in CONTACT})
        for k in CONTACT:
            for j in range(3):
                arm,src,keys=next_plan(q,e)
                self.assertEqual(arm,k if j==0 else 'continue')
                self.assertEqual(src,'chosen' if j==0 else str(q['next_id']-1))
                self.assertEqual(keys,['startup',k])
                if not j:q['contact_tested'].append(k)
                q['stalls']=(j+1)%3
                q['jobs'].append(dict(mode='bare',id=str(q['next_id']),init=src,changed=keys,rollback=j==2))
                q['next_id']+=1
        self.assertIsNone(next_plan(q,e))
    def test_signal(self):
        w=actor_weights(A0/'checkpoints/human.npz')
        def sim(keys,cls,prev=None):
            conf=recipe(dict(mode='bare',seed=5601,repairs=['impact','startup']+keys),dict(cut=[.92,1.01],source=[]))
            return cls('bare').collect((1,conf,w,np.full(26,.02,np.float32),prev,90))
        a=sim([],Balance);b=sim(list(CONTACT),Contact)
        for i in [1,2,3]:np.testing.assert_array_equal(a[i],b[i])
        np.testing.assert_array_equal(a[4][:,[0,2,3,4]],b[4][:,[0,2,3,4]])
        self.assertTrue((b[4][:,1]<a[4][:,1]).any())
        a2=sim([],Balance,a[-1]);b2=sim(list(CONTACT),Contact,b[-1])
        np.testing.assert_array_equal(a2[1],b2[1])
        self.assertEqual(b2[-1]['local']['batches'],2)
if __name__=='__main__':unittest.main()
