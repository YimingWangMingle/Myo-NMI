"""Contract tests for pre-locked C1 statistics and coverage."""
import copy,unittest
from c1score import pairs,summary

def fake(i):
    return dict(source=i,index=i,human='frozen',start_sha=str(i),split='c1test',
        speed_input=1.25,passed=True,old=True,completed=True,fall=False,gap=38.,hinge=0.,hard=True,
        seconds=90.,speed=.9,per_m=10.,post_per_m=10.,first5=9.,abs_dy=.6,motor=.4)

class Stats(unittest.TestCase):
    def setUp(self):
        self.x=[fake(i) for i in range(30)]
        self.y=copy.deepcopy(self.x)
        for r in self.x:r['per_m']=9.
    def test_bootstrap(self):
        a=pairs(self.x,self.y)
        self.assertEqual(a['valid'],30)
        self.assertTrue(a['criteria_met'])
        self.assertAlmostEqual(a['ci'][0],10.)
        self.assertEqual(a,pairs(self.x,self.y))
    def test_pair_eligibility(self):
        for r in self.x[10:]:r['passed']=False
        self.x[0]['speed']=.86
        a=pairs(self.x,self.y)
        self.assertEqual((a['valid'],a['common_matched'],a['ci']),(9,29,None))
        self.assertFalse(a['criteria_met'])
        self.assertFalse(a['stability_ok'])
        for r in self.x:r['passed']=False
        self.assertIsNone(pairs(self.x,self.y)['mean_pct'])
    def test_guard(self):
        self.x[0]['speed']=.88
        self.assertFalse(pairs(self.x,self.y)['criteria_met'])
        self.x[2]['source']=7
        with self.assertRaises(AssertionError):pairs(self.x,self.y)
    def test_cutoff(self):
        for r in self.x[:3]:r['passed']=False
        self.assertTrue(summary(self.x)['qualifies'])
        self.x[0]['gap']=51.
        self.assertFalse(summary(self.x)['qualifies'])
        self.x[0]['gap']=45.
        self.x[3]['passed']=False
        self.assertFalse(summary(self.x)['qualifies'])
    def test_integrity(self):
        for key in ('start_sha','human','index','split','speed_input'):
            y=copy.deepcopy(self.y);y[3][key]=None
            with self.assertRaises(AssertionError):pairs(self.x,y)
if __name__=='__main__':unittest.main()

