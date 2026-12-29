import unittest
from knee_audit import *
class KneeTests(unittest.TestCase):
    def test_nominal_and_fall(self):
        role=H if H in ('A','B') else 'A'
        name='sequential-027-bare' if role=='A' else 'direct-003-passive'
        f=STAGE/'evaluation'/role/name
        full=one(f,1 if role=='A' else 3,role)
        self.assertEqual(full['tick_count'],4501)
        self.assertLess(full['maxerr_Nm'],1.e-8)
        self.assertFalse(full['selection'])
        for v in full['by_side'].values():
            d=v['steady']
            self.assertGreater(d['events'],20)
            self.assertEqual(d['per_event_offset_ms'],list(range(-100,120,20)))
            for side in ('before','after'):
                ext=d['extensor_Nm'][side];flex=d['flexor_magnitude_Nm'][side]
                self.assertGreaterEqual(min(ext,flex),0.)
                self.assertAlmostEqual(ext-flex,d['total_extension_Nm'][side],places=9)
        fall=one(f,8,role)
        self.assertTrue(fall['fall'])
        for v in fall['by_side'].values():self.assertEqual(v['steady'],dict(events=0))
    def test_signs(self):
        e=setup('bare');e.reset(0);m=e.m;d=e.d
        a=np.zeros((m.nu,m.nv))
        u=unpack(m,d,a)
        for i in (0,1):
            self.assertGreater(u[i*13+9,i],0.)
            self.assertLess(u[i*13+2,i],0.)
            self.assertLess(abs(u[i*13+11,i]),1.e-10)
        np.testing.assert_allclose(u.sum(0),d.qfrc_actuator[KNEES],atol=1.e-9)
if __name__=='__main__':unittest.main()
