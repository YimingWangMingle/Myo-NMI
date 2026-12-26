"""Pre-lock checks for partitioning, matched metrics and dynamic presentation."""
import unittest
from p0 import *
from report import merge,paired


class SplitTest(unittest.TestCase):
    def test_partition(self):
        a,b=[[] for _ in range(2)]
        for i in range(30):
            for m in MODES:
                r=dict(index=i,source=i,mode=m,host='AB'[i//15],human='fixed',split='heldout',start_sha=str(i),
                       passed=True,completed=True,per_m=10 if m=='passive' else 9,per_s=7,
                       first5=8,speed=.9)
                [a,b][i//15].append(r)
        self.assertEqual(len(merge([a,b])),150)
        self.assertRaises(AssertionError,merge,[a,b[:-1]+[b[0]]])
        stats,_=paired(a+b)
        self.assertEqual(stats[0]['N'],30)
        self.assertAlmostEqual(stats[0]['mean'],10)
        b[0]['start_sha']='different'
        self.assertRaises(AssertionError,merge,[a,b])

    def test_scripts(self):
        expected=[(1.,1.),(1.,1.),(.98,.95),(.98,.95),(.993,.9825)]
        np.testing.assert_allclose([capacity(t,90) for t in (0,20,50,60,90)],expected)
        with np.load(D/'starts/train.npz') as t,np.load(D/'starts/dev.npz') as d,np.load(D/'starts/heldout.npz') as v:
            assert not (set(t['source'])&set(v['source']) or set(d['source'])&set(v['source']))
            self.assertEqual(len(set(v['source'])),30)


if __name__=='__main__':
    unittest.main()

