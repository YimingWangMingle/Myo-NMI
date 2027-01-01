from host_gate import require_worker
require_worker()
import unittest
from retain_service import *
class Ordinary(unittest.TestCase):
    def test_rank(self):
        def case(h,c,t,o=10):return dict(hard=dict(ok=c,hard=h),ordinary=dict(ok=o,hard=0),retention=t,loss=float(h))
        base=case(4,6,8)
        self.assertEqual(retention.choose_recovery([base,case(0,8,3),case(0,7,9,9)]),0)
        self.assertEqual(retention.choose_recovery([base,case(0,8,3),case(1,6,8),case(2,5,9)]),2)
    def test_replay(self):
        install()
        assert s.recipe is recipe_retain and opt.optimize is search_retain
        from multiprocessing import get_context
        from concurrent.futures import ProcessPoolExecutor
        w=weights(T/'latest.npz')
        with ProcessPoolExecutor(2,mp_context=get_context('fork')) as pool:
            a=pool.submit(rs.sweep,(0,200,w,False)).result()
            b=pool.submit(opt.sweep,(0,200,w,False)).result()
            z=pool.submit(rs.early,(0,w,200)).result()
            self.assertEqual(a['speed'],b['speed'])
            self.assertEqual(a['nsub'],z['nsub'])
            self.assertEqual(a['clearance'],z['clearance'])
        self.assertTrue(a['ok'] and b['ok'] and z['ok'])
    def test_projection(self):
        w=weights(T/'latest.npz')
        obs=rs.sweep((0,175,w,True))[1]['obs']
        m=retention.attenuate(w,obs,.5)
        self.assertEqual(m.shape,(129,129))
        self.assertLessEqual(np.linalg.norm(m,2),1+1.e-7)
        self.assertGreater(np.linalg.eigvalsh(m).min(),0.)
if __name__=='__main__':unittest.main()
