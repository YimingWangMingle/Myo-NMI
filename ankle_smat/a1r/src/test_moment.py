from host_gate import require_worker
require_worker()
from unittest import TestCase,main
from tempfile import TemporaryDirectory
from moment_study import *
import moment_run as service
class Constrained(TestCase):
    def setUp(self):
        self.path=T/'latest.npz';self.w=weights(self.path);self.v=read('queue/stride.json')
        self.c=settings(self.path,self.v,0,87026)
        service.setup_moment()
    def test_locks(self):
        validate(self.c)
        self.assertIs(service.s.recipe,service.recipe_moment)
        self.assertIs(prior.optimization,optimization)
        self.assertIs(service.prior.restore_contact,service.last.prior.restore_contact)
        self.assertIs(block.PPO,prior.DeepLearner)
        self.assertEqual(len(service.module_ids()),8)
        self.assertEqual(service.choose_seed([],dict(balanced='ok'),2,True),'ok')
        for flag in [dict(count=40),dict(split='dev'),dict(trainable='exo'),dict(mode='passive'),dict(fit_source='unused'),dict(normal=self.c['normal'][:10]),dict(epochs=100),dict(observer="bad"),dict(bend=0.),dict(stop_cost=[0.,0.])]:
            with self.assertRaises(AssertionError):validate(dict(self.c,**flag))
        with self.assertRaises(ValueError):allow('A2')
        with self.assertRaises(ValueError):bank('test')
        if H in ('A','B'):self.assertEqual(service.signature_moment()['moment_update.py'],sha('src/moment_update.py'))
    def test_constraint(self):
        rng=np.random.default_rng(1173)
        a=rng.normal(size=(200,12))
        gram=a.T@a+.1*np.eye(12)
        rhs=rng.normal(size=12);g=rng.normal(size=(12,2));target=np.array([.1,-.18])
        free,fixed=constrained.tangent(gram,rhs,g,target)
        np.testing.assert_allclose(g.T@fixed,target,rtol=1.e-8)
        np.testing.assert_allclose(gram@free,rhs,atol=1.e-10)
        a,b=constrained.tangent(gram,rhs,np.zeros_like(g),target)
        np.testing.assert_array_equal(a,b)
        bad=dict(ok=False,steps=410,limit=416,clearance=-.1)
        self.assertGreater(penalty(bad,None,self.c),145.)
        baseline=dict(eligible=9,hard=1,safe=8,recovery=6,loss=5)
        self.assertEqual(choose_head([baseline,dict(baseline,safe=4,loss=1),dict(baseline,hard=2,loss=1),dict(baseline,loss=2)]),3)
    def test_rollout(self):
        c=self.c;w=self.w;ids=c['normal'][:6]
        with TemporaryDirectory(dir='logs') as td, concurrent.futures.ProcessPoolExecutor(2,mp_context=multiprocessing.get_context('fork'),initializer=init_worker) as pool:
            dst=Path(td)
            seq=list(pool.map(serialize_sweep,[(i,264,w,True) for i in ids]))
            items=[x for r,x in seq if r['ok']]
            use=[r['i'] for r,x in seq if r['ok']][:1]
            self.assertTrue(use)
            basis,fit,x=build(w,items,c)
            zero=np.zeros(44);m=cf.sensitivity(w,x[::3],lambda v:apply(w,basis,v),44)
            self.assertTrue(np.isfinite(m).all())
            for a,b in zip(apply(w,basis,zero),w,strict=True):np.testing.assert_array_equal(a,b)
            z=pairs(np.random.default_rng(4),2,.055)
            self.assertEqual(z.shape,(12,44))
            probe=[zero,zero,z[0]]
            a,ns,t=estimate(pool,dst,'check',w,basis,probe,use,264,c)
            b,s,k=estimate(None,dst,'check',w,basis,probe,use,264,c)
            self.assertEqual((ns,t),(s,k));self.assertLessEqual(ns,264*24*2)
            self.assertEqual(grade(a[0],c),grade(b[1],c))
            with self.assertRaises(AssertionError):estimate(None,dst,'check',w,basis,probe,use,370,c)
            with self.assertRaises(AssertionError):estimate(None,dst,'check',w,basis,probe,c['normal'][-1:],264,c)
            r,y=checked_packet((use[0],264,w))
            u,v=a[0][0]
            for name in ['ok','speed','drift','clearance','i','nsub','hash']:self.assertEqual(r[name],u[name])
            np.testing.assert_array_equal(y,v)
            self.assertEqual(np.shape(u['knee']),(2,4))
            self.assertGreaterEqual(cost(u,v,c),penalty(u,v,c))
            self.assertTrue(np.isfinite(rank_finish(a[0]*10,c)['loss']))
            state=dict(actor=zero,base=a[0],path=zero,scale=c['scale'])
            def exhibit(label,params):
                self.assertTrue(np.all(np.isfinite(params)))
                return [a[0]]*len(params)
            change,report=moment_step(exhibit,state,c,np.random.default_rng(3),1,m)
            self.assertTrue(report['fit']);self.assertEqual(report['pairs'],12)
            self.assertEqual(report['index'],-1)
            np.testing.assert_array_equal(change['actor'],zero)
            fail=[(dict(ok=False),None)]
            self.assertIsNone(propose_update(a[0],[fail]*24,z,c)[0])
    def test_forces(self):
        i=self.c['normal'][1]
        e=sim();restore(e,i);m=e.m;feet=foot_ids(m)
        self.assertIs(e.bank,bank('train'))
        self.assertIsNone(e.suit)
        w=align(self.w)
        for _ in range(55):
            d=e.d
            before=d.qpos.copy()
            ledger=separate(e)
            foot=attribution(e,feet)
            np.testing.assert_array_equal(before,d.qpos)
            np.testing.assert_allclose(ledger[:,2],foot[:,:4].sum(1),atol=1.e-6)
            np.testing.assert_allclose(abs(ledger[:,1]),limit(e),atol=1.e-6)
            checked_step(e,load()[1].actor(w,obs(e)))
            if e.fell or e.min_gap<-1.e-8:break
        with self.assertRaises(AssertionError):packet_moment((-1,200,w))
if __name__=='__main__':main()
