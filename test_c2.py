"""Preflight checks. Never integrate an episode from a sealed bank."""
import unittest
import torch
from c2common import *
from c2residual import inputs,request,actor_loss,networks,logp,physical,schedule,require_human
from c2probe import curve
from walker import capacity
class Gate(unittest.TestCase):
    def test_activity(self):
        w=Walker();w.reset(40)
        base=actor(S/'nominal.npz')
        delta=actor(S/'context.npz')
        for i in range(1001):
            rho=capacity(i/50,90)
            live=w.device()
            act=request('true',base,delta,live,rho,sampled=np.array([1.,-1.]))
            np.testing.assert_array_equal(act,forward(base,live))
            np.testing.assert_array_equal(act,request('fixed',base,delta,live,(.98,.95)))
        self.assertAlmostEqual(inputs('true',live,(.99,.975))[1],.5)
        self.assertEqual(inputs('robust',live,(.98,.95))[1],1.)
        np.testing.assert_array_equal(inputs('robust',live,(.98,.95))[0],inputs('robust',live,(1.,1.))[0])
        for cond in ((.95,.98),(.983,.973)):
            x,g=inputs('true',live,cond);y,h=inputs('swapped',live,cond)
            self.assertEqual(g,h);np.testing.assert_array_equal(x[4:],y[4:][::-1])
    def test_gradient(self):
        torch.manual_seed(27)
        a,v=networks('true');b,v2=networks('robust')
        self.assertEqual(sum(p.numel() for p in a.parameters()),sum(p.numel() for p in b.parameters()))
        x=torch.randn(5,6);mu=a(x)
        self.assertTrue(torch.all(mu==0))
        mu.retain_grad()
        raw=torch.randn(5,2)*.1
        old=logp(mu,raw,.1).detach()
        adv=torch.arange(5.).float()
        self.assertIsNone(actor_loss(mu,raw,old,.1,adv,torch.zeros(5)))
        loss,kl=actor_loss(mu,raw,old,.1,adv,torch.tensor([0.,.2,0.,.8,1.]))
        self.assertAlmostEqual(kl.item(),0.)
        loss.backward()
        self.assertEqual(float(mu.grad[[0,2]].abs().sum()),0.)
        self.assertGreater(float(mu.grad.abs().sum()),0.)
    def test_replay(self):
        w=Walker();z=readbank(starts('dev'));rng=np.random.default_rng(123)
        init(w,actor(S/'human.npz'),z,0)
        for _ in range(6):w.step(exo=w.device()[:2]*.1)
        sp=snapshot(w,rng)
        def go():
            rows=[]
            for j in range(24):
                w.step(exo=rng.uniform(-.1,.1,2))
                rows.append(np.r_[w.save(),w.obs(),w.hist,w.out,w.path_vy,w.k])
            return rows
        x=go();restore(w,sp,rng)
        np.testing.assert_array_equal(x,go())
    def test_script(self):
        spec=schedule(133,8)
        for k in range(0,4501,5):
            np.testing.assert_allclose(physical(spec[1],k/50),capacity(k/50,90),atol=1e-12)
        self.assertEqual(spec,schedule(133,8))
        with self.assertRaises(PermissionError):require_human(R/'never-qualified')
    def test_baseline(self):
        w=Walker();w.reset(20)
        base=actor(S/'nominal.npz')
        act=request('base',None,base,w.device(),(1.,1.))
        np.testing.assert_array_equal(act,forward(base,w.device()))
        w.k=55
        cmd,_=w.shield(np.array([.05,-.12]))
        np.testing.assert_allclose(cmd,[.20,-.48])
if __name__=='__main__':unittest.main()
