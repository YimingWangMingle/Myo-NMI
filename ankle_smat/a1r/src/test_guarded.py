from host_gate import require_worker
require_worker()
import unittest
import verify_idle as idle
import guarded_run as service
from guarded_transfer import *
class Clearance(unittest.TestCase):
    def test_pressure(self):
        def check(mem=4600,swap=0,speed=890,pct=(.93,.94),phase='ppo'):
            return idle.assign(8,4,mem,swap,speed,900,pct,.94,phase)[0]
        self.assertEqual(check(),7)
        self.assertEqual(check(swap=10),0)
        self.assertEqual(check(mem=2500),0)
        self.assertEqual(check(speed=710),3)
        self.assertEqual(check(pct=(.99,.99),phase='search'),3)
        self.assertIsNotNone(idle.longer);self.assertIsNotNone(idle.do_audit)
    def test_contacts(self):
        from contact_events import missed
        f=np.zeros((90,2))
        f[:22,0]=100.;f[24:26,0]=30.;f[46:72,0]=900.;f[17:55,1]=600.
        on,hits=events(f);r=missed(on,hits,0)
        self.assertEqual(len(r),1)
        self.assertEqual((r[0]['off'],r[0]['duration'],r[0]['gap']),(2,2,22))
        f[25,0]=0.
        self.assertFalse(missed(*events(f),0))
    def test_worker(self):
        v=read('queue/stride.json')
        w=weights(T/'latest.npz')
        # The new feature computation cannot change a single step of the physics path.
        r,y=wf.packet((0,270,w))
        u,h=packet_release((0,270,w));diagnosis=u.pop('release')
        self.assertEqual(jsonstr(u),jsonstr(r))
        np.testing.assert_array_equal(y,h)
        self.assertGreater(diagnosis['n'],0)
        service.setup_guarded();self.assertIs(service.opt.optimize,guarded_search)
        self.assertEqual(len(lineage.CHANNELS),14)
        self.assertIs(lineage.wf.packet,checked_packet)
        self.assertIs(lineage._original_sweep,serialize_sweep)
        c=plan_guarded(T/'latest.npz',v,3,203);validate(c)
        for bad in [dict(split='dev'),dict(mode='active'),dict(profile='tamper'),dict(normal=c['hard'])]:
            with self.assertRaises(AssertionError):validate(dict(c,**bad))
        with self.assertRaises(ValueError):bank('formal')
        with self.assertRaises(ValueError):allow('A2')
        with concurrent.futures.ProcessPoolExecutor(2,mp_context=multiprocessing.get_context('fork'),initializer=init_worker) as pool:
            r,t=pool.submit(lineage._original_sweep,(0,350,w,True)).result()
            beta,proof=prepare(w,2,[t],1.8)
            self.assertLess(proof['pre_rms'][1],proof['pre_rms'][0])
            def net(z):return lineage.tb.actor(w,beta,z)
            mu=np.zeros(14)
            for a,b in zip(net(mu),w,strict=True):np.testing.assert_array_equal(a,b)
            mat=sensitivity(w,t['obs'][::4],net,len(mu));cov=np.eye(len(mu))*.01
            z=lineage.population(np.random.default_rng(781),24,0,mu,cov,mu,mu,c,mat)
            data=list(pool.map(lineage.wf.packet,[(0,225,net(x)) for x in z[6:14]]))
            out=adapt_population(z[6:14],data,mu,cov,mu,c,0)
            self.assertEqual(len(out[3]),14)
            self.assertTrue(np.isfinite(grade(data,c)))
            np.testing.assert_array_equal(pool.submit(lineage.wf.packet,(0,270,w)).result()[1],y)
if __name__=='__main__':unittest.main()
