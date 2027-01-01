from host_gate import require_worker
require_worker()
from unittest import TestCase,main
from tempfile import TemporaryDirectory
import refresh_fit as fit
import load_credit as lc
import renew_run as service
from basis import *
class Renewal(TestCase):
    def setUp(self):
        self.v=read('queue/stride.json')
        self.path=T/'latest.npz'
        self.w=weights(self.path)
    def test_scope(self):
        with self.assertRaises(ValueError):allow('A2')
        with self.assertRaises(ValueError):bank('test')
        with self.assertRaises(AssertionError):fit.replay((next(i for i in range(96) if i not in self.v['legal']),self.path,fit.EMPTY,500,None))
        with self.assertRaises(AssertionError):fit.replay((self.v['hard'][0],self.path,np.zeros((250,26)),500,None))
        bad=dict(lc.plan(0),split='dev')
        with self.assertRaises(AssertionError):lc.bilateral(np.zeros((80,4)),np.zeros(80),700.,bad,target())
        with self.assertRaises(ValueError):service.install_mode('exo')
        self.assertEqual(service.parent_for([],dict(balanced='best'),0,True),'best')
        self.assertEqual(len(service.module_ids()),6)
        if H in ('A','B'):
            service.setup_renew()
            self.assertIs(service.s.recipe,service.recipe_renew)
            self.assertEqual(service.signature_renew()['renew_human.py'],sha('src/renew_human.py'))
    def test_copy(self):
        i=self.v['normal'][5]
        with TemporaryDirectory(dir='logs') as temp:
            d=Path(temp)
            a=fit.replay((i,self.path,fit.EMPTY,62,None))
            b=fit.replay((i,self.path,fit.EMPTY,62,d))
            for k in a:self.assertEqual(a[k],b[k])
            self.assertFalse(b['valid'])
            with np.load(d/f'{i:02}.npz') as z:
                np.testing.assert_array_equal(z['action'],z['baseline'])
            self.assertEqual(fit.time_scale(fit.EMPTY,25).shape,(25,26))
            c=fit.time_scale(np.ones((3,26),'f'),100)
            self.assertGreater(c[0,0],c[-1,0])
    def test_projection(self):
        e=fit.sim();samples=[]
        for idx in self.v['legal']:
            fit.restore(e,idx);samples.append(fit.obs(e).copy())
        x=np.array(samples,'f');assert x.shape==(89,67)
        y=np.array([load()[1].actor(self.w,v) for v in x]);y[:12]=np.clip(y[:12]+.04,-1.,1.)
        group=list(fit.maps(self.w,x,y,np.arange(len(y))<12,4.))
        self.assertEqual(len(group),10)
        for q in group:
            for a,b in zip(q[:4],self.w[:4],strict=True):np.testing.assert_array_equal(a,b)
        a=dict(good=10,difficult=6,violations=1,early=6,loss=.13)
        self.assertEqual(fit.pick([a,dict(a,difficult=9,good=9),dict(a,violations=2,difficult=10),dict(a,early=5)]),3)
    def test_lane(self):
        for role in H:
            service.install_mode(role)
            c=service.proposal('R1_recovery' if role=='A' else 'R2_gait','bare','joint' if role=='A' else 'gait',16251,T/'latest.pt',
                            self.v['legal'],self.v['hard'],'test','train-only recovery continuity')
            c.update(practice=service.caps.pattern(0) if role=="A" else {},load_credit=lc.plan(3),intervention={})
            lane=service.ppo.Lane('bare')
            def collect(state=None):return lane.collect((0,c,self.w,np.full(26,.022,'f'),state,90))
            row=collect()
            self.assertEqual(row[1].shape,(512,67))
            self.assertEqual(row[3].shape,(512,26))
            self.assertTrue(np.isfinite(row[4]).all())
            self.assertTrue(lane.e.bank is bank('train') and lane.e.suit is None)
            self.assertTrue(set(x[0] for x in row[6])<=set(c['legal']))
            self.assertEqual(row[-1]['local']['limit'],250 if role=='A' else 4500)
            if role=='B':
                note=row[-1]['contact_credit'];self.assertGreater(note['n'],0)
                self.assertTrue(np.isfinite(note['value']))
                a=collect(row[-1])
                # The post-collection shaping can change value targets but cannot change state or actions.
                c['load_credit']=lc.plan(1)
                b=collect(row[-1])
                np.testing.assert_array_equal(a[3],b[3]);np.testing.assert_array_equal(a[1],b[1])
                self.assertNotEqual(a[-1]['contact_credit']['value'],b[-1]['contact_credit']['value'])
    def test_boundary(self):
        z=np.zeros((124,4));z[63:95,0]=690.;z[63:95,2]=6.
        base,events=lc.bilateral(z,np.zeros(len(z)),760.,lc.plan(1),target())
        self.assertTrue(len(events)>0 and np.any(base[:63]))
        b=np.zeros(len(z));b[61]=1
        exact,_=lc.bilateral(z,b,760.,lc.plan(1),target())
        self.assertTrue(np.all(exact[:62]==0.))
if __name__=='__main__':main()
