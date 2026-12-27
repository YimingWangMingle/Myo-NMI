"""Contracts before C1 development and frozen evaluation."""
import unittest
import numpy as np
from c1signal import draw, profile, encode, observe, migrate, check, ALL
from c1prepare import R, S
from p0r_conf import starts
from p0r_auto import sha, get
from walker import capacity, Walker, actor, forward

class C1(unittest.TestCase):
    def test_schedule(self):
        for k in range(4501):
            np.testing.assert_allclose(profile(k/50,90,(.02,.05)),capacity(k/50,90),atol=1e-12)
        rg=np.random.default_rng(1)
        d=np.array([draw(rg) for _ in range(200)])
        self.assertEqual(np.linalg.matrix_rank(d),2)
        self.assertTrue(d.min()==0 and d.max()<=.05)
        x=(.98,.95)
        for n,y in [('revised',[-.4,-1]),('fixed',[0,0]),('swapped',[-1,-.4])]:
            np.testing.assert_allclose(encode(n,x),y,atol=1e-7)
        for h in [30,60,90]:
            self.assertAlmostEqual(profile(h,h,(.02,.05))[1],.9825)
    def test_separation(self):
        prev=set()
        for n in ['train','dev','heldout','wide','blind','c1test']:
            with np.load(starts(n),allow_pickle=False) as z:
                new=set(map(int,z['source']))
                self.assertFalse(prev & new)
                self.assertEqual(set(z['split']),{n})
                if n=='c1test':
                    self.assertEqual(len(new),30)
                    self.assertEqual(sha(starts(n)),get(starts(n).with_suffix('.json'))['digest'])
                    self.assertTrue((np.bincount((z['fraction']*6).astype(int))==5).all())
            prev|=new
    def test_policy_migration(self):
        import torch as t
        from torch import nn
        def net(k):
            layers=[nn.Linear(6,128),nn.Tanh(),nn.Linear(128,64),nn.Tanh(),nn.Linear(64,k)]
            return nn.Sequential(*(layers+([nn.Tanh()] if k==2 else [])))
        ck=t.load(S/'old-context.pt',map_location='cpu',weights_only=True)
        a,b=net(2),net(1)
        a.load_state_dict(ck['actor']);b.load_state_dict(ck['critic'])
        migrate(a,b)
        w=Walker();w.reset(10)
        for x in [(1.,1.),(.98,.95),(.95,.98)]:
            old=forward(actor(S/'old-context.npz'),w.device(x))
            y=a(t.tensor(observe(w,'revised',x))).detach().numpy()
            np.testing.assert_allclose(y,old,atol=1e-6)
        self.assertEqual(ck['step'],53248)
        self.assertEqual(len(ALL),8)
    def test_no_induced_physics_change(self):
        w=Walker();w.reset(10)
        rho=(.98,.95);w.scale.set(rho)
        for mode in ('fixed','swapped','revised'):
            obs=observe(w,mode,rho)
            self.assertEqual(len(obs),6)
            np.testing.assert_allclose(np.array(w.scale.ratios())[:,0],rho)
            self.assertTrue(np.array_equal(obs[:4],w.device()))
        x=np.array([capacity(i/50,90) for i in range(1020)])
        for mode in ('revised','swapped','fixed'):
            enc=np.stack([np.r_[np.zeros(4),encode(mode,r)] for r in x])
            check(mode,dict(capacity=x,exo_in=enc))
        with self.assertRaises(AssertionError):check('revised',dict(capacity=x,exo_in=enc))
if __name__=='__main__':unittest.main()

