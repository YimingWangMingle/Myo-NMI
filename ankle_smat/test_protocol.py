"""Run in the private workspace, including boundary and negative controls."""
from trials import *
from gait import condition,target,error,from_sim,mean,features
from resources import cpus
from reference import lookup
import unittest

class Acceptance(unittest.TestCase):
    def setUp(self):
        self.ok=dict(fall=False,nsub=108000,elapsed_s=90.,speed_m_s=.81,lateral_m=1.,hard=False,
            both_5s=True,alternating=True,finite=True,in_bounds=True,single_reset=True)
    def test_edges(self):
        for speed in (.81,.99):
            for dy in (-1.,1.):self.assertEqual(gate(dict(self.ok,speed_m_s=speed,lateral_m=dy)),[])
        for key,val in dict(fall=True,nsub=107999,elapsed_s=89,speed_m_s=.99000001,lateral_m=-1.00000001,
                      hard=True,both_5s=False,alternating=False,finite=False,in_bounds=False,single_reset=False).items():
            self.assertTrue(gate(dict(self.ok,**{key:val})),key)
    def test_event(self):
        f=np.array([[0,0],[20,0],[0,0],[20,0],[20,20],[20,20]],float)
        on,hits=events(f)
        self.assertEqual(np.argwhere(hits).tolist(),[[4,0],[5,1]])
        self.assertTrue(np.array_equal(on[-1],[1,1]))
    def test_rolling(self):
        x=np.zeros((4501,2),bool);x[501::250,0]=True;x[626::250,1]=True
        self.assertEqual(rolling(x,4500),(True,True))
        x[751,0]=False;self.assertEqual(rolling(x,4500),(False,False))
    def test_denominator(self):
        perfect=dict(strict=True,fall=False,hard=False,steady=dict(worst=[0]*7))
        fails=dict(strict=False,fall=True,hard=False)
        for n in [21,22,24]:
            rows=[perfect]*n+[fails]*(24-n)
            self.assertEqual(condition(rows)['walk'],n>=22)
        self.assertFalse(condition([perfect]*23+[dict(fails,hard=True)])['walk'])
        self.assertFalse(condition([perfect]*6)['walk'])
        self.assertFalse(condition([dict(perfect,steady=None)]*24)['gait'])
    def test_worse(self):
        t=target();v={k:q.copy() for k,q in t.items()}
        v['curves'][1,2]+=3;v['scalars'][0,2]+=.25
        np.testing.assert_allclose(error(t,v)[1],[0,0,3,0,0,0,.25],atol=1e-12)
    def test_reference(self):
        self.assertEqual(lookup()['selected'][0],'5')
        t=target();self.assertTrue(np.all(t['tol']>0))
    def test_bank(self):
        for name in ('test','formal','heldout','../any'):
            with self.assertRaises(ValueError):bank(name)
        self.assertEqual([len(bank(k)['state']) for k in ('train','wide','challenge')],[96,24,12])
    def test_cpu(self):self.assertEqual(cpus('0-3,5,8-9'),{0,1,2,3,5,8,9})
    def test_welded_plane(self):
        h,_=host();b,w=h.inputs();e=environment('bare',b);e.reset(1);m=e.m;d=e.d
        feet=foot_ids(m);grf=[];res=[]
        gid=m.geom('ground-plane').id
        self.assertNotEqual(m.geom_bodyid[gid],0)
        self.assertEqual(m.body_weldid[m.geom_bodyid[gid]],0)
        self.assertTrue(any(gid in c.geom for c in d.contact))
        for i in range(250):
            force=vertical(m,d,feet).sum()
            grf.append(force)
            # Account for the actual, slightly tilted pelvis translation axis.
            z=d.xaxis[m.joint('pelvis_ty').id]
            rhs=d.qfrc_constraint[m.joint('pelvis_ty').dofadr[0]]
            w6=np.empty(6);world=np.zeros(3)
            for n,c in enumerate(d.contact):
                a,b=c.geom
                if (a in feet)==(b in feet):continue
                mj.mj_contactForce(m,d,n,w6)
                world+=((1. if b in feet else -1.)*c.frame.reshape(3,3).T@w6[:3])
            self.assertAlmostEqual(force,world[2],7)
            res.append(abs(rhs-z@world))
            e.step(h.actor(w,e.observe()),np.zeros(2))
        self.assertLess(max(res),1.e-6)
        self.assertTrue(.90<np.mean(grf)/e.mg<1.10)
    def test_contact_order(self):
        h,_=host();e=environment('passive',bank('train'));e.reset(1)
        self.assertEqual(e.observe().shape,(67,))
        self.assertEqual(e.exo_observation().shape,(12,))
        np.testing.assert_array_equal(e.exo_observation()[8:],np.zeros(4))
        self.assertEqual([e.m.sensor(n).adr[0] for n in ('r_foot','l_foot','r_toes','l_toes')],e.si)
    def test_parity(self):
        # Check measured forces, position and per-physics-step activation against the original host.
        h,_=host();b,w=h.inputs();e=environment('pulse',b);e.reset(1)
        r,_,v,z=simulate('pulse',1,'train',1)
        for i in range(r['ticks']):
            rows=e.step(h.actor(w,e.observe()),h.pulse(i))
            np.testing.assert_array_equal(e.d.qpos,v['qpos'][i+1])
            np.testing.assert_array_equal(e.previous_force,z[int(v['phys_index'][i+1])-1,:,7])
        self.assertAlmostEqual(e.integral,v['act2_integral'].sum(),10)
        self.assertLess(r['tau_error_Nm'],1e-9)
if __name__=='__main__':unittest.main(verbosity=2)
