"""Unit checks only. Fixtures stay in memory and never enter experiment files."""
import unittest
from h2stats import *
from h2plan import eligible,observe,select

class Contracts(unittest.TestCase):
    def test_grid(self):
        grid=tasks()
        self.assertEqual(len(grid),1308)
        self.assertEqual(len({v['key'] for v in grid}),1308)
        self.assertEqual({v['split'] for v in grid},{'wide','train','challenge'})
        self.assertEqual([sum(v['queue']==q for v in grid) for q in ('base','e1','challenge','cal','e2','e3')],
                         [24,120,12,480,288,384])
        self.assertEqual([sum(v['bin']==i and v['split']=='train' for v in sources()) for i in range(6)],[4]*6)

    def test_clock_and_capacity(self):
        for c,r in schedules().items():
            self.assertTrue(np.all(r[:1001]==1.))
            np.testing.assert_allclose(r[2500],LOW[c])
            np.testing.assert_allclose(r[3000],LOW[c])
            np.testing.assert_allclose(r[-1],1-(1-np.array(LOW[c]))*(.35+.65/1500))
            if c in CAP[:4]:
                self.assertTrue(np.all(observe(r)[1001:]==c))
                cue={'Mild':'Mirrored','Mirrored':'Mild'}.get(c,c)
                self.assertTrue(np.all(observe(r,True)[1001:]==cue))
        cfg=get(R/'wave.json')
        a,b=[Phase(.24,(0,0),cfg,name) for name in (F,Y)]
        for i in range(9):
            np.testing.assert_array_equal(a.action(i,(0,0))[0],b.action(i,(0,0))[0])
        self.assertEqual(b.action(9,(1,0))[1],0.)
        self.assertNotEqual(a.action(9,(1,0))[1],0.)
        self.assertTrue(b.action(100,(1,0))[2])
        for ctl in ACT:self.assertAlmostEqual(np.mean(gain(ctl)**2),1.)
        self.assertTrue(gain(L)[1]>gain(L)[0])
        self.assertTrue(gain(T)[1]<gain(T)[0])
        self.assertTrue(np.array_equal(gain(L),gain(T)[::-1]))

    def test_selector_isolation_and_ties(self):
        # Abstract rows exercise the ranking contract only.
        data=[dict(id=str(i)+c+a,source=i,split='train',cap=c,ctl=a,protocol='unit',passed=True,
                   completed=True,speed=.9,J=1.,severe=False) for i in range(24) for c in CAP[:4] for a in ACT]
        self.assertEqual(select(data)['uniform']['chosen'],Y)
        for v in data:
            if v['ctl']==L and v['cap']=='Mild':v['J']=.93
        self.assertEqual(select(data)['uniform']['chosen'],L)
        for v in data:
            if v['ctl']==L:v['severe']=True
        self.assertEqual(select(data)['uniform']['chosen'],Y)
        for v in data:v['severe']=True
        self.assertIsNone(select(data)['uniform']['chosen'])
        with self.assertRaises(AssertionError):select([dict(data[0],split='wide')]+data[1:])

    def test_pairs(self):
        a=dict(passed=True,speed=.89,J=1.)
        self.assertTrue(eligible(a,a))
        self.assertFalse(eligible(dict(a,passed=False),a))
        self.assertFalse(eligible(dict(a,speed=.94),a))
        self.assertFalse(eligible(dict(a,J=None),a))
        self.assertEqual(boot([0.]*9),(None,None))
        self.assertEqual(boot([0.]*10),(0.,0.))
        self.assertEqual(boot(list(range(10))),boot(list(range(10))))

if __name__=='__main__':unittest.main()

