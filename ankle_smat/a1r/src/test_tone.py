from host_gate import require_worker
require_worker()
from unittest import TestCase,main
from tone_study import *
import tone_run as service
class Tone(TestCase):
    def setUp(self):
        service.setup_tone()
        self.v=read("queue/stride.json")
        self.path=T/'latest.npz'
        self.c=plan_tone(self.path,self.v,2,64052)
    def test_contract(self):
        validate_tone(self.c)
        self.assertIs(service.opt.optimize,search_tone)
        self.assertIs(service.s.recipe,service.recipe_tone)
        self.assertEqual(service.choose_seed([],dict(balanced='base'),2,True),'base')
        for z in [dict(mode='passive'),dict(ancestor={'unsafe':True}),dict(trainable='suit'),dict(groups=LABELS),
                  dict(split='dev'),dict(normal=self.c['normal'][1:]),dict(survey='stale')]:
            with self.assertRaises(AssertionError):validate_tone(dict(self.c,**z))
        with self.assertRaises(ValueError):bank('formal')
        with self.assertRaises(ValueError):allow('A2')
        backup=active.evolve
        with self.assertRaisesRegex(ValueError,'stop'):
            with install_tone():
                self.assertIs(active.evolve,evolve_tone)
                self.assertIs(previous_search.validate_branch,validate_tone)
                raise ValueError('stop')
        self.assertIs(active.evolve,backup)
    def test_trajectory(self):
        w=weights(self.path);c=self.c
        ids=self.v['normal']
        with concurrent.futures.ProcessPoolExecutor(2,mp_context=multiprocessing.get_context('fork'),initializer=init_worker) as pool:
            inputs=list(pool.map(serialize_sweep,[(i,273,w,True) for i in ids[:4]]))
            seq=[v for r,v in inputs if r['ok']]
            beta,fit=fit_tone(w,c,seq)
            def actor(z):return stance.net(w,beta,z)
            for t in trials()[::8]:
                a=actor(np.r_[t/SCALE,np.zeros(15)])
                for desired,value in zip(adjust(w,t),a,strict=True):np.testing.assert_array_equal(desired,value)
            M=cohort.sensitivity(w,seq[0]['obs'][::3],actor,28)
            rng=np.random.default_rng(3241);mu=np.zeros(28);cov=np.eye(28)*.005
            x0=design_tone(rng,40,0,mu,cov,mu,mu,c,M)
            x=design_tone(rng,40,1,mu,cov,mu,mu,c,M)
            for z in [x0,x]:
                self.assertEqual(z.shape,(40,28))
                self.assertLessEqual(np.max(np.diag(z@M@z.T)),c['radius']**2+1.e-8)
                for a,b in zip(actor(z[0]),w,strict=True):np.testing.assert_array_equal(a,b)
            rows=list(pool.map(checked_packet,[(ids[0],245,actor(t)) for t in x[:6]]))
        self.assertTrue(rows[0][0]['ok'])
        self.assertTrue(np.isfinite(loss_tone(*rows[0],c)))
        with install_tone():
            d=rank_tone(rows*3,c,10)
            self.assertEqual(select_tone([d,dict(d,eligible=d['eligible']-2,loss=-1000.)],c),0)
            tests=[rows[0]]*80
            y=evolve_tone(x,tests,mu,cov,mu,c,1)
            self.assertEqual(y[-1]['pairs'],16)
            self.assertGreater(np.linalg.eigvalsh(y[1]).min(),0.)
            u=evolve_tone(x0,(rows*14)[:80],mu,cov,mu,c,0)
            self.assertTrue(np.isfinite(u[0]).all())
if __name__=='__main__':main()
