from host_gate import require_worker
require_worker()
from unittest import TestCase,main
from exchange_study import *
import exchange_run as service
class Exchange(TestCase):
    def setUp(self):
        service.setup_exchange()
        self.v=read("queue/stride.json")
        self.path=T/'latest.npz'
        self.c=plan_exchange(self.path,self.v,2,64052)
    def test_contract(self):
        validate_exchange(self.c)
        self.assertIs(service.opt.optimize,search_exchange)
        self.assertIs(service.s.recipe,service.recipe_exchange)
        self.assertEqual(service.choose_seed([],dict(balanced='base'),2,True),'base')
        for z in [dict(mode='passive'),dict(ancestor={'unsafe':True}),dict(trainable='suit'),dict(groups=LABELS),
                  dict(split='dev'),dict(normal=self.c['normal'][1:]),dict(perturbation='stale')]:
            with self.assertRaises(AssertionError):validate_exchange(dict(self.c,**z))
        with self.assertRaises(ValueError):bank('formal')
        with self.assertRaises(ValueError):allow('A2')
        backup=active.evolve
        with self.assertRaisesRegex(ValueError,'stop'):
            with install_exchange():
                self.assertIs(active.evolve,evolve_tone)
                self.assertIs(previous_search.validate_branch,validate_exchange)
                raise ValueError('stop')
        self.assertIs(active.evolve,backup)
    def test_division(self):
        cases=witnesses();c=self.c
        self.assertEqual(len(cases),2)
        hold=c['normal'][-20:]
        self.assertFalse(any(set(v['used'])&set(hold) for v in cases))
        a=c['normal'].copy();j=a.index(cases[0]['used'][0]);a[j],a[-1]=a[-1],a[j]
        with self.assertRaises(AssertionError):validate_exchange(dict(c,normal=a))
        for r in cases:
            a=waveform(np.asarray(r['prototype']))
            self.assertTrue(np.isfinite(a).all() and np.max(abs(a))<=1.6)
            self.assertTrue(r['evidence_only'] and r['split']=='train')
        self.assertEqual(direct().shape,(40,28))
    def test_trajectory(self):
        w=weights(self.path);c=self.c
        ids=self.v['normal']
        with concurrent.futures.ProcessPoolExecutor(2,mp_context=multiprocessing.get_context('fork'),initializer=init_worker) as pool:
            inputs=list(pool.map(serialize_sweep,[(i,273,w,True) for i in ids[:4]]))
            seq=[v for r,v in inputs if r['ok']]
            beta,fit=fit_exchange(w,c,seq)
            def actor(z):return stance.net(w,beta,z)
            self.assertTrue(np.isfinite(beta).all() and beta.shape==(28,26,129))
            moved=actor(direct()[4])
            for j in range(4):np.testing.assert_array_equal(moved[j],w[j])
            self.assertGreater(np.linalg.norm(moved[4]-w[4]),.001)
            M=cohort.sensitivity(w,seq[0]['obs'][::3],actor,28)
            rng=np.random.default_rng(3241);mu=np.zeros(28);cov=np.eye(28)*.005
            x0=design_exchange(rng,40,0,mu,cov,mu,mu,c,M)
            x=design_exchange(rng,40,1,mu,cov,mu,mu,c,M)
            for z in [x0,x]:
                self.assertEqual(z.shape,(40,28))
                self.assertLessEqual(np.max(np.diag(z@M@z.T)),c['radius']**2+1.e-8)
                for a,b in zip(actor(z[0]),w,strict=True):np.testing.assert_array_equal(a,b)
            rows=list(pool.map(checked_packet,[(ids[0],245,actor(t)) for t in x[:6]]))
        self.assertTrue(rows[0][0]['ok'])
        self.assertTrue(np.isfinite(exchange_loss(*rows[0],c)))
        with install_exchange():
            d=rank_exchange(rows*3,c,10)
            self.assertEqual(select_exchange([d,dict(d,eligible=d['eligible']-2,loss=-1000.)],c),0)
            tests=[rows[0]]*80
            y=evolve_tone(x,tests,mu,cov,mu,c,1)
            self.assertEqual(y[-1]['pairs'],16)
            self.assertGreater(np.linalg.eigvalsh(y[1]).min(),0.)
            u=evolve_tone(x0,(rows*14)[:80],mu,cov,mu,c,0)
            self.assertTrue(np.isfinite(u[0]).all())
if __name__=='__main__':main()
