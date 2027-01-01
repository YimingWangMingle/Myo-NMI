from host_gate import require_worker
require_worker()
import unittest
import contact_run as ctl
import extended_observer as watch
from contact_fit import *
class BoundedStudy(unittest.TestCase):
    def test_cap(self):
        rng=np.random.default_rng(331)
        X=rng.normal(size=(18,68));D=X@X.T
        z=np.vstack([np.zeros(18),rng.normal(size=(48,18))])
        r=restrict(z,D,.04)
        self.assertLessEqual(np.max(np.sqrt(np.einsum('ni,ij,nj->n',r,D,r))),.040000001)
        np.testing.assert_array_equal(z[0],r[0])
    def test_rank(self):
        def record(h,n,k,x):return dict(hard=h,safe=n,recovery=k,loss=x)
        rows=[record(0,8,4,4.),record(1,10,5,.1),record(0,7,6,.1),record(0,9,3,.2),record(0,9,5,3.)]
        self.assertEqual(local_pick(rows),4)
    def test_worker(self):
        ctl.configure();watch.configure_extra()
        self.assertIs(ctl.s.recipe,ctl.propose)
        self.assertIs(ctl.opt.optimize,search)
        self.assertIs(watch.monitor_api.audit,watch.do_audit)
        w=weights(T/'latest.npz')
        v=dict(normal=list(range(60)),hard=list(range(60,72)))
        with concurrent.futures.ProcessPoolExecutor(2,mp_context=multiprocessing.get_context('fork')) as p:
            r,t=p.submit(wf._original_sweep,(0,255,w,True)).result()
            self.assertTrue(r['ok'])
            for j in range(3):
                c=spec_for(T/'latest.npz',v,j,23)
                k=c['knots'];groups=c['groups'];dim=len(groups)*k
                beta,d=response_direction(w,k,[t])
                def net(z):return tempo.policy(w,beta,z,groups)
                mat=sensitivity(w,t['obs'][::3],net,dim)
                self.assertGreater(np.linalg.eigvalsh(mat).min(),0.)
                for a,b in zip(net(np.zeros(dim)),w,strict=True):np.testing.assert_array_equal(a,b)
            a,b=p.submit(wf.packet,(0,750,w)).result()
            self.assertTrue(a['ok']);self.assertEqual(len(b),816)
            r=guard([(a,b)]*18,c['weights'],10)
            self.assertTrue(np.isfinite(r['loss']))
        with self.assertRaises(ValueError):allow('A2')
        with self.assertRaises(ValueError):bank('formal')
if __name__=='__main__':unittest.main()
