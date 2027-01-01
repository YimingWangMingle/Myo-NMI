from host_gate import require_worker
require_worker()
from unittest import TestCase,main
from tempfile import TemporaryDirectory
from deep_study import *
import deep_run as service
class EntireActor(TestCase):
    def setUp(self):
        self.path=T/'latest.npz'
        self.w=weights(self.path);self.v=read('queue/stride.json')
        service.setup_deep()
        self.c=settings(self.path,self.v,2,96117)
    def test_contract(self):
        self.assertIs(service.s.recipe,service.recipe_deep)
        self.assertIs(block.PPO,DeepLearner)
        self.assertEqual(len(service.module_ids()),5)
        self.assertIs(service.prior.restore_contact,service.last.prior.restore_contact)
        self.assertEqual(service.choose_seed([],dict(balanced='ok'),0,True),'ok')
        validate(self.c)
        for item in (dict(mode='passive'),dict(split='dev'),dict(trainable='exo'),dict(normal=self.c['normal'][2:]),dict(share=[1,0,0]),dict(count=41),dict(event='bad'),dict(window=5)):
            with self.assertRaises(AssertionError):validate(dict(self.c,**item))
        with self.assertRaises(ValueError):allow('A2')
        with self.assertRaises(AssertionError):ready(self.v['hard'][0],self.path)
        with self.assertRaises(ValueError):bank('test')
        if H in ('A','B'):self.assertEqual(service.signature_deep()['deep_basis.py'],sha('src/deep_basis.py'))
    def test_measurements(self):
        c=self.c;w=self.w;ids=c['normal'][:5]
        with TemporaryDirectory(dir='logs') as td, concurrent.futures.ProcessPoolExecutor(2,mp_context=multiprocessing.get_context('fork'),initializer=init_worker) as pool:
            dest=Path(td)
            z=list(pool.map(serialize_sweep,[(i,298,w,True) for i in ids]))
            good=[x for r,x in z if r['ok']];self.assertTrue(good)
            self.assertTrue(all(r['hash']==arr(bank('train')['state'][r['i']]) for r,x in z))
            basis,detail,x=inverse_basis(w,c,good)
            zero=np.zeros(NCOEF);m=action_metric(w,basis,x[::3])
            self.assertTrue(np.isfinite(m).all())
            for u,v in zip(project(w,basis,zero),w,strict=True):np.testing.assert_array_equal(u,v)
            v=np.random.default_rng(1).normal(size=NCOEF)*.035
            self.assertTrue(all(not np.array_equal(u,a) for u,a in zip(project(w,basis,v),w,strict=True)))
            head=project(w,basis,v*.01)
            actual=np.sqrt(np.mean((run_network(w,x[::3])[-1]-run_network(head,x[::3])[-1])**2))
            self.assertAlmostEqual(actual,.01*np.sqrt(v@m@v),delta=max(1.e-5,.08*actual))
            d=list(pool.map(prepare_trial,[(i,self.path) for i in ids]))
            anchors=[q for q in d if q['ready']]
            trials=list(pool.map(shot,[(q,w,c['weight']) for q in anchors]))
            self.assertTrue(any(r['usable'] for r,y in trials))
            k=next(k for k,(r,y) in enumerate(trials) if r['usable'])
            guide=anchors[k]
            with self.assertRaises(AssertionError):shot((dict(guide,split='dev'),w,1.))
            x=[zero,zero,v];note=[guide];starts=c['normal'][10:11]
            a,ns,ctrl=run_batch(pool,dest,'test',w,basis,c,x,note,starts)
            b,t,u=run_batch(None,dest,'test',w,basis,c,x,note,starts)
            self.assertEqual((ns,ctrl),(t,u))
            self.assertTrue(0<ns<=2*24*(170+c['frames']))
            self.assertEqual(group_cost(a[0]),group_cost(b[1]))
            self.assertEqual(a[0][0][0]['check'],b[0][0][0]['check'])
            with self.assertRaises(AssertionError):run_batch(pool,dest,'test',w,basis,c,x,note,c['normal'][-2:])
            initial=(zero,zero,zero,c['scale']);q=scatter(np.random.default_rng(782),c,1,*initial,m)
            self.assertEqual(q.shape,(40,NCOEF))
            self.assertLessEqual(np.max(np.diag(q@m@q.T)),c['radius']**2+1.e-8)
            output,r=transfer_step(initial,q,[a[0][:1]]*40,a[0][:1],c)
            self.assertEqual(r['pairs'],16);self.assertEqual(r['selected'],-1)
            self.assertTrue(np.isfinite(output[2]).all())
    def test_pick(self):
        base=dict(hard=1,safe=10,eligible=10,recovery=6,loss=15)
        self.assertEqual(choose_head([base,dict(base,safe=0,loss=1.),dict(base,hard=2,loss=2.),dict(base,loss=13.)]),3)
if __name__=='__main__':main()
