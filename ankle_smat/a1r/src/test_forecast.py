from host_gate import require_worker
require_worker()
import unittest
import forecast_run as f
from precursor import *
class Forecast(unittest.TestCase):
    def test_risk(self):
        q=np.zeros((8,2))
        q[:,1]=np.linspace(.06,.31,8)
        a=hazard(q,True,4)
        self.assertEqual(a.shape,(8,2,4))
        self.assertLessEqual(a.max(),1.)
        self.assertTrue((a[:,0]==0).all())
        self.assertEqual(a[-1,1,0],1.)
        self.assertLess(hazard(q,False,4)[-1,1,0],1.)
    def test_rank(self):
        base=dict(ok=True,steps=100,limit=100,instability=.1,clearance=.02,speed=.9,drift=.02)
        unsafe=dict(base,ok=False,clearance=-.001)
        fallen=dict(base,ok=False,steps=21)
        self.assertLess(rating([base]*16),rating([unsafe]+[base]*15))
        self.assertLess(rating([unsafe]+[base]*15),rating([fallen]+[base]*15))
    def test_port(self):
        f.configure()
        self.assertIs(f.block.PPO,f.ForecastPPO)
        self.assertIs(f.s.recipe,f.forecast_recipe)
        w=weights(T/'latest.npz')
        with concurrent.futures.ProcessPoolExecutor(2,mp_context=multiprocessing.get_context('fork')) as pool:
            data=list(pool.map(collect_prefix,[(i,w,150) for i in [0,1,2,3,4,5,6,7]]))
            self.assertTrue(all(a[0]['split']=='train' for a in data))
            beta,fit=regress(w,data,4,19.)
            u=project_risk(w,beta,np.zeros((4,4)))
            for a,b in zip(w,u,strict=True):np.testing.assert_array_equal(a,b)
            row=pool.submit(stable_sweep,(0,150,u,False)).result()
            self.assertEqual(row['nsub'],data[0][0]['nsub'])
            self.assertEqual(row['speed'],data[0][0]['speed'])
            with self.assertRaises(AssertionError):collect_prefix((26,w,5))
    def test_restrictions(self):
        with self.assertRaises(ValueError):allow('A2')
        with self.assertRaises(ValueError):bank('formal')
        with self.assertRaises(ValueError):allow('R1_recovery','device')
if __name__=='__main__':unittest.main()
