from host_gate import require_worker
require_worker()
import unittest,multiprocessing
from concurrent.futures import ProcessPoolExecutor
from tempo_run import *
class Tempo(unittest.TestCase):
    def test_covariance(self):
        cov=np.eye(12);m=np.zeros(12);z=np.random.default_rng(37).normal(size=(24,12))
        a,b=tempo.update(m,cov,z,np.sum(z**2,1))
        self.assertEqual(a.shape,(12,));np.testing.assert_allclose(b,b.T,atol=1.e-10)
        self.assertGreater(np.linalg.eigvalsh(b).min(),0)
    def test_protection(self):
        def row(n,h,e):return dict(safe=n,recovery=1,hard=h,loss=e)
        self.assertEqual(tempo.safe_pick([row(7,2,8.),row(6,0,1.),row(8,3,2.),row(7,1,5.)]),3)
    def test_models(self):
        configure()
        w=weights(T/'latest.npz')
        self.assertIs(opt.optimize,tempo.search)
        with ProcessPoolExecutor(2,mp_context=multiprocessing.get_context('fork')) as ex:
            s,v=ex.submit(tempo.sweep,(0,280,w,True)).result()
            a=ex.submit(tempo.response_sweep,(0,280,w,False)).result()
            self.assertEqual(a['speed'],s['speed'])
            for j in [0,1,2]:
                p=tempo.specification(T/'latest.npz',dict(normal=list(range(40)),hard=[42,45,46,49]),j,419)
                b,_=tempo.response_direction(w,p['knots'],[v])
                u=tempo.policy(w,b,np.zeros(p['knots']*len(p['groups'])),p['groups'])
                for x,y in zip(w,u,strict=True):np.testing.assert_array_equal(x,y)
                self.assertTrue(np.isfinite(tempo.score(a,p)))
            self.assertTrue(a['ok'])
if __name__=='__main__':unittest.main()
