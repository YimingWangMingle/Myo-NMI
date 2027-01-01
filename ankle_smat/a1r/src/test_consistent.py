from host_gate import require_worker
require_worker()
from unittest import TestCase,main
from tempfile import TemporaryDirectory
from consistent_study import *
import consistent_run as service
class Consistency(TestCase):
    def setUp(self):
        service.setup_consistent()
        self.v=read('queue/stride.json');self.path=T/'latest.npz'
        self.c=make_plan(self.path,self.v,1,244251)
    def test_boundary(self):
        self.assertIs(service.opt.optimize,run_search)
        self.assertIs(service.s.recipe,service.recipe_consistent)
        self.assertEqual(service.choose_seed([],dict(balanced='bare'),0,True),'bare')
        validate_field(self.c)
        for patch in [dict(split='dev'),dict(trainable='exo'),dict(mode='passive'),dict(epoch=2,cycle_window=1),dict(count=16),
                      dict(normal=self.c['normal'][1:]),dict(outer='invalid'),dict(field='invalid')]:
            with self.assertRaises(AssertionError):validate_field(dict(self.c,**patch))
        with self.assertRaises(ValueError):bank('test')
        with self.assertRaises(ValueError):allow('A2')
    def test_periodic(self):
        p=np.array([[-1.,0.],[.25,.035],[.99,1.7],[12.,1.]])
        a=kernel(p,.04);b=kernel(p+1,.04)
        np.testing.assert_allclose(a,b,atol=1.e-10)
        self.assertTrue(np.all(a>=0.))
        self.assertEqual(len(COMPONENTS),WIDTH)
        self.assertEqual(len(set(COMPONENTS)),WIDTH)
        self.assertLessEqual(np.sum(a>0.,2).max(),4)
    def test_measure(self):
        rng=np.random.default_rng(44);w=weights(self.path);c=self.c;ids=self.v['normal'][16:20]
        with TemporaryDirectory(dir='logs') as temp, concurrent.futures.ProcessPoolExecutor(2,mp_context=multiprocessing.get_context('fork'),initializer=init_worker) as pool:
            dest=Path(temp)
            b,M,f,nsub,ticks=fit_setup(pool,ids,w,c,dest)
            self.assertTrue(nsub>0 and np.isfinite(M).all())
            self.assertEqual(b.shape,(WIDTH,26,129))
            top=np.zeros(WIDTH)
            for x,y in zip(corrected_actor(w,b,top),w,strict=True):np.testing.assert_array_equal(x,y)
            self.assertTrue(all(not np.any(b[28+i,j]) for i in range(13*STEPS) for j in range(26) if j%13!=i%13))
            state=dict(top=top,momentum=top,direction=top,scale=c['scale'])
            z=probes(rng,state,0,c,M)
            self.assertEqual(z.shape,(32,WIDTH))
            self.assertLessEqual(np.max(np.diag(z@M@z.T)),c['radius']**2+1.e-8)
            v,sub,t=gather(pool,dest,'one',b,w,np.vstack([top,top,z[:2]]),[ids[0]],251)
            again,s,u=gather(None,dest,'one',b,w,np.vstack([top,top,z[:2]]),[ids[0]],251)
            self.assertEqual((sub,t),(s,u))
            self.assertLessEqual(t,3*251)
            self.assertEqual(v[0][0][0]['speed'],again[1][0][0]['speed'])
            self.assertTrue(v[0][0][0]['ok'])
            with self.assertRaises(AssertionError):gather(None,dest,'one',b,w,np.vstack([top,z[:3]]),[ids[0]],251)
            center=v[0]*3
            proposal,info=advance_field(state,0,z,[center]*32,center,c)
            self.assertEqual(info['pairs'],14)
            self.assertFalse(info['accepted'])
            self.assertEqual(info['first'],info['winner'])
            path=probes(rng,proposal,1,c,M)
            self.assertTrue(np.isfinite(path).all())
            value=grade_test(v[0]*18,c)
            self.assertEqual(pick_test([value,dict(value,eligible=value['eligible']-2,loss=-1.)],c),0)
            with self.assertRaises(AssertionError):gather(None,dest,'bogus',b,w,z,[999],251)
if __name__=='__main__':main()
