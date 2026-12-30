"""No learnable or external data. Run once per kit in a fresh interpreter."""
import unittest,sys
from closed import *
from mechanics import geometry,static,dynamic,unilateral
v=os.environ.get('KIT','14')
class Adapter(unittest.TestCase):
    def test_contact(self):
        e=env(v,'bare',0);m,d=e.m,e.d
        ground=[m.geom(s).id for s in ('ground-plane','terrain')]
        self.assertTrue(all(m.body_weldid[m.geom_bodyid[g]]==0 for g in ground))
        f=foot_ids(m);p=np.zeros(2);grounded=set()
        for _ in range(50):
            p+=vertical(m,d,f)
            for c in d.contact:
                for g in ground:
                    if g in c.geom:grounded.add(g)
            mj.mj_step(m,d)
        self.assertEqual(len(grounded),2);self.assertTrue(p.sum()>0)
    def test_mapping(self):
        a=init(v,2);self.assertTrue(abs(a['obs'][64]-.9)<1e-6)
        self.assertTrue(np.array_equal(a['act'],B['state'][2,129:155]))
        self.assertTrue(np.abs(a['action']).max()<=1)
        self.assertEqual(arr(np.r_[a['qpos'],a['qvel'],a['act']]),read(T/'previous.json')['records'][2]['init_hash'])
    def test_recoil(self):
        self.assertEqual(unilateral(-2.,-1.,0.,DT),(0.,0.,0.))
        f,a,e=unilateral(-1.,-1.,5.,.01)
        self.assertEqual(f,0);self.assertAlmostEqual(a,5/np.e);self.assertAlmostEqual(e+.001*a*a,.025)
    def test_independent(self):
        self.assertAlmostEqual(geometry(0.)[0],250.)
        for r in [static(v,7,None,smoke=True),dynamic(v,'A0','constant',None,count=50)]:
            a=r['audit'];self.assertLess(a['force_error'],.1);self.assertLess(a['torque_error'],.05)
            self.assertLess(a['pair'],.01);self.assertEqual(a['bad'],0)
    def test_phase_and_contact(self):
        c=Phase()
        self.assertTrue((c.at(0,np.zeros(2))>1).all())
        c.at(1,np.ones(2)*30)
        self.assertTrue((c.at(2,np.ones(2)*30)==0).all())
    def test_device(self):
        r=simulate(7 if v=='14' else 6,1,None,.08)
        self.assertFalse(r['hard_force']);self.assertEqual(r['nsub'],96)
        self.assertFalse(r['strict'])
    def test_load_limit(self):
        ex=load(v)[2];args=dict(span_mm=270.,rest_mm=260.,stroke_mm=50.,dt_s=DT,cuff_rigid=False,kb=2. if v=='14' else 4.)
        r=ex.tension(100,**args)
        if v=='14':
            self.assertAlmostEqual(r['total_N'],120);self.assertAlmostEqual(r['active_N'],100)
            self.assertAlmostEqual(r['passive_N'],20)
        else:self.assertEqual(r['total_N'],100)
    def test_isolation(self):
        with self.assertRaises(AssertionError):load('11' if v=='14' else '14')
if __name__=='__main__':unittest.main(verbosity=2)
