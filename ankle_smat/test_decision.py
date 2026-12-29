"""Negative and positive boundaries for the release audit. No experiment is launched."""
import unittest
from decision import decide
def trial(host,mode,passed=True,checksum='key'):
    return dict(host=host,mode=mode,init_hashes=checksum,rank=[int(passed)],development_pass=passed)
def grid():
    return [trial('A','bare'),trial('A','mass',False),trial('A','passive')]+[trial('B','passive',False) for _ in range(3)]
class Release(unittest.TestCase):
    def test_no_bypass(self):
        for items in ([],[trial('A','bare')],grid()[:-1],grid()[1:],
                      [trial('A','bare'),trial('A','mass'),trial('B','passive'),trial('B','passive')]):
            x=decide(items)
            self.assertFalse(x['eligible_for_release_audit'])
            self.assertFalse(x['active_training_permitted'])
    def test_budget_and_inputs(self):
        r=grid()
        self.assertTrue(decide(r)['eligible_for_release_audit'])
        self.assertFalse(decide(r)['active_training_permitted'])
        r[-1]['init_hashes']='mismatch'
        self.assertFalse(decide(r)['eligible_for_release_audit'])
    def test_required(self):
        for k in (0,2):
            r=grid();r[k]['development_pass']=False
            self.assertFalse(decide(r)['eligible_for_release_audit'])
if __name__=='__main__':unittest.main(verbosity=2)
