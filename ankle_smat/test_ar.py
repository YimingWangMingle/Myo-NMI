from ar_study import *
import unittest,importlib.util
class Test(unittest.TestCase):
    def test_boundary(self):
        for t,k in [(0,50),(4,0),(1,250),(1,300)]:
            self.assertEqual(coefficient(6,t,k),0.)
        self.assertAlmostEqual(coefficient(6,1,249),np.exp(-1./6),6)
    def test_identity(self):
        c=recipe(dict(seed=5601,mode='bare',repairs=['saturation','impact','startup','stratify']),dict(cut=[.92,1.01],source=[]))
        c.update(ar_lag=0)
        w=actor_weights(A0/'checkpoints/human.npz')
        x=(1,c,w,np.full(26,.025,np.float32),None,90)
        a=Contact('bare').collect(x);b=Correlated('bare').collect(x)
        for j in [1,2,3,4,5]:np.testing.assert_array_equal(a[j],b[j])
        c['ar_lag']=6
        v=Correlated('bare').collect(x)
        self.assertFalse(np.array_equal(v[3],b[3]))
        x=(*x[:4],v[-1],90)
        p1=Correlated('bare').collect(x);p2=Correlated('bare').collect(x)
        for j in [1,2,3,4,5]:np.testing.assert_array_equal(p1[j],p2[j])
        self.assertEqual(p1[-1]['local']['batches'],2)
    @unittest.skipUnless(importlib.util.find_spec('torch'),'run on the training host')
    def test_density(self):
        T=torchlib();T.manual_seed(5601)
        pi=T.nn.Linear(5,26)
        n=2*W['horizon'];x=T.randn(n,5);a=T.zeros(n,26);s=T.zeros(n,5)
        sigma=T.linspace(.01,.1,26);z=T.randn(n,26)
        old=[];prev=None
        for k in range(n):
            tick=k%370
            s[k,4]=tick+1
            alpha=coefficient(6,k%W['horizon'],tick)
            ans,log,prev=propose_action(pi(x[k]).detach().numpy(),sigma.numpy(),z[k].numpy(),alpha,prev)
            a[k]=T.from_numpy(ans);old.append(log)
        rho,amp=coefficients(T,s,6)
        ids=np.random.default_rng(9).permutation(n)
        test=conditional(pi,x,a,sigma,rho,amp,ids)
        np.testing.assert_allclose(test.detach().numpy(),np.asarray(old)[ids],atol=.0003,rtol=.00005)
        ratio=(test-T.tensor(np.asarray(old)[ids])).exp()
        self.assertLess(float((ratio-1).abs().max().detach()),.001)
        test.mean().backward()
        self.assertTrue(all(T.isfinite(w.grad).all() for w in pi.parameters()))
        self.assertEqual(float(rho[512]),0.)
        self.assertEqual(float(rho[370]),0.)
        self.assertEqual(float(rho[250]),0.)
        self.assertAlmostEqual(float(rho[249]),float(np.exp(-1./6)),6)
if __name__=='__main__':unittest.main()
