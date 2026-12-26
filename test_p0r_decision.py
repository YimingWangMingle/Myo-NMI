"""Contract fixtures for qualification and pairing. No data or simulated trials."""
import unittest
from p0r_results import decide
from p0 import MODES
class DecisionTest(unittest.TestCase):
    def setUp(self):
        self.fixture=[dict(mode=m,index=i,source=i,split='blind',start_sha=str(i),passed=True,completed=True,
                    hard=True,hinge=0.,gap=40.,abs_dy=.3,dy=.3,peak_dy=.5,seconds=90.,speed=.90,old=True,
                    alt=22,fall=False,per_m=(.97 if m=='nominal' else 1.)) for i in range(30) for m in MODES]
    def test_rules(self):
        self.assertTrue(decide(self.fixture)['passed'])
        for row in self.fixture:
            if row['mode']=='nominal': row['speed']=.86
        d=decide(self.fixture)
        self.assertFalse(d['passed'])
        self.assertTrue(d['stable'])
        self.assertEqual(d['tests']['nominal']['n'],0)
        self.assertIsNone(d['tests']['nominal']['ci'])
    def test_gate(self):
        self.fixture[1]['gap']=50.01
        self.assertFalse(decide(self.fixture)['stable'])
        self.fixture[2]['start_sha']='other'
        with self.assertRaises(AssertionError):decide(self.fixture)
    def test_missing(self):
        with self.assertRaises(AssertionError):decide(self.fixture[1:])
        self.fixture[0]['split']='dev'
        with self.assertRaises(AssertionError):decide(self.fixture)
if __name__=='__main__':unittest.main()

