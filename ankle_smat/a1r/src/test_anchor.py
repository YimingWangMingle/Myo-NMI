from host_gate import require_worker
require_worker()
from unittest import TestCase,main
from anchor_study import *
import anchor_run as service
class Alternative(TestCase):
    def setUp(self):
        service.setup_anchor()
        self.v=read('queue/stride.json')
        self.path=T/'latest.npz'
        self.c=plan_branch(self.path,self.v,0,47431,None)
    def test_protection(self):
        validate_branch(self.c)
        for change in [dict(mode='active'),dict(trainable='exo'),dict(split='dev'),dict(filter_source='q'),dict(stage2='x'),dict(ancestor=dict(origin='x'))]:
            with self.assertRaises(AssertionError):validate_branch(dict(self.c,**change))
        self.assertEqual(service.choose_seed([],dict(balanced='safe'),3,True),('safe',None))
        self.assertIs(service.opt.optimize,refine_search)
        self.assertIs(service.s.recipe,service.recipe_anchor)
        with self.assertRaises(ValueError):allow('A2')
        with self.assertRaises(ValueError):bank('formal')
    def test_ranking(self):
        def batch(lock,speed,n):
            sample=dict(ok=True,release=dict(locked=lock),speed=speed,err=[13.,9.56,6.3,.29],drift=.28,repeated=0,split='train')
            return dict(all=[dict(sample,i=i,ok=i<n) for i in range(18)],safe=6,hard=1,recovery=3)
        rows=[batch(.5,.86,10),batch(.47,.85,8),batch(.2,.87,5),batch(.6,.78,9),batch(.23,.84,9)]
        v=dict(validation=rows,selected=4,checked=list(range(18)))
        self.assertEqual([x['index'] for x in ranking(v)],[1,3])
        rows[1]['all'][4]['split']='dev'
        with self.assertRaises(AssertionError):ranking(v)
    def test_sweep(self):
        w=weights(self.path);c=self.c;ids=self.v['normal']
        self.assertIs(choose_initial(w,c,self.path,None),w)
        with concurrent.futures.ProcessPoolExecutor(2,mp_context=multiprocessing.get_context('fork'),initializer=init_worker) as pool:
            samples=list(pool.map(serialize_sweep,[(i,281,w,True) for i in ids[:4]]))
            good=[d for r,d in samples if r['ok']]
            original=stance.LONG
            mat,stat=fit_branch(w,c,good)
            self.assertIs(stance.LONG,original)
            def actor(z):return stance.net(w,mat,z)
            D=len(LABELS);mu=np.zeros(D);cov=np.eye(D)*.005
            M=cohort.sensitivity(w,good[0]['obs'][::3],actor,D)
            z=sample(np.random.default_rng(531),40,0,mu,cov,mu,mu,c,M)
            for a,b in zip(w,actor(z[0]),strict=True):np.testing.assert_array_equal(a,b)
            data=list(pool.map(checked_packet,[(ids[0],252,actor(a)) for a in z[:5]]))
        q=rank_branch(data*3,c,10)
        self.assertEqual(select_branch([q,dict(q,eligible=q['eligible']-2,loss=-100.)],c),0)
        first=active.evolve(z,data*16,mu,cov,mu,c,0)
        self.assertTrue(np.isfinite(first[0]).all())
        next_step=active.evolve(z,data*16,mu,cov,mu,c,1)
        self.assertGreater(np.linalg.eigvalsh(next_step[1]).min(),0.)
if __name__=='__main__':main()
