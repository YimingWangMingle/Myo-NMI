import unittest
from balance_study import *
class Check(unittest.TestCase):
    def test_window(self):
        self.assertEqual([schedule(i) for i in (0,31,32,43,44,61)],[5,5,30,30,90,90])
        self.assertEqual(penalty('low_com',.95,1.3,[.92,1.]),0.)
        self.assertAlmostEqual(penalty('low_com',.88,1.,[.92,1.]),3./HZ)
        self.assertAlmostEqual(penalty('fast_com',.95,1.25,[.92,1.]),3./HZ)
        self.assertRaises(ValueError,penalty,'n/a',.9,1.,[.92,1.])
    def test_ties(self):
        x=np.ones((8,2));mask=np.arange(8)<4
        np.testing.assert_array_equal(association(x,mask,np.ones(8,bool))['concordance'],[.5,.5])
        x[:4,0]-=.5;x[:4,1]+=.5
        np.testing.assert_array_equal(association(x,mask,np.ones(8,bool))['concordance'],[1.,1.])
        self.assertRaises(ValueError,association,x,mask,mask)
    def test_unique(self):
        q=dict(mode='bare',best=dict(bare=dict(id='x',repairs=[])),jobs=[],balance_tested=[])
        proof=dict(eligible=[False,True,True])
        self.assertEqual(suggest(q,proof),'fast_com')
        q['balance_tested'].append('fast_com')
        self.assertEqual(suggest(q,proof),'short_practice')
        q['best']['bare']['repairs']=['revisit']
        self.assertIsNone(suggest(q,proof))
    def test_transition(self):
        p=dict(cut=[.92,1.0],source=[])
        weights=actor_weights(A0/'checkpoints/human.npz')
        def collect(arm,cls,prev=None):
            c=setup(dict(seed=5601,mode='bare',repairs=['startup','impact']+arm),p)
            row=cls('bare').collect((0,c,weights,np.full(26,.02,np.float32),prev,90))
            return row
        r=collect([],Loading)
        for key in [[],['low_com'],['fast_com']]:
            z=collect(key,Balance)
            for idx in (1,2,3):np.testing.assert_array_equal(r[idx],z[idx])
            np.testing.assert_array_equal(r[4][:,[0,2,3,4]],z[4][:,[0,2,3,4]])
            if key:self.assertTrue(np.any(z[4][:,1]<r[4][:,1]))
            else:np.testing.assert_array_equal(r[4],z[4])
        a=collect(['short_practice'],Balance)
        b=collect(['short_practice'],Balance,a[-1])
        self.assertEqual(b[-1]['local']['batches'],2)
        self.assertEqual(set(b[-1]['local']['lengths']),{5})
        self.assertGreaterEqual(len(b[-1]['local']['lengths']),4)
if __name__=='__main__':unittest.main()
