from host_gate import require_worker
require_worker()
import unittest
from stance_study import *
from stance_teacher import label,envelopes,sustained_trial
import stance_run as service
class Loading(unittest.TestCase):
    def setUp(self):
        service.setup_stance()
        self.path=T/'latest.npz';self.data=read('queue/stride.json')
        self.c=plan_stance(self.path,self.data,1,73551)
    def test_permissions(self):
        validate_stance(self.c);self.assertIs(service.opt.optimize,study_stance)
        self.assertIs(service.s.recipe,service.recipe_stance)
        self.assertEqual(service.parent_stance([],dict(balanced='safe'),0,True),'safe')
        for x in [dict(mode='mass'),dict(split='dev'),dict(trainable='exo'),dict(mechanism=''),dict(hard=[]),dict(pulse_count=1),dict(groups=[])]:
            with self.assertRaises(AssertionError):validate_stance(dict(self.c,**x))
        with self.assertRaises(ValueError):bank('formal')
        with self.assertRaises(ValueError):allow('A2')
    def test_same_action(self):
        i=self.data['normal'][0];w=weights(self.path)
        r,t=serialize_sweep((i,180,w,True))
        q,z=sustained_trial((i,180,w,envelopes()[0],True))
        self.assertEqual(q['split'],'train')
        for k in ['action','obs','force','qpos']:np.testing.assert_array_equal(t[k],z[k])
        np.testing.assert_array_equal(label(np.array([21.,35.]),(1,1.,1,17,0)),np.zeros(26))
        self.assertLess(holding(1,(1.,1,2,18))[OFFSET+6,22],0.)
    def test_population(self):
        p=self.path;w=weights(p);c=self.c
        rng=np.random.default_rng(43);dim=len(LABELS)
        with concurrent.futures.ProcessPoolExecutor(2,mp_context=multiprocessing.get_context('fork'),initializer=init_worker) as pool:
            data=list(pool.map(serialize_sweep,[(i,294,w,True) for i in self.data['normal'][:4]]))
            seq=[t for r,t in data if r['ok']]
            beta,stats=fit_long(w,c['knots'],seq,guard=c['regularization'])
            def mapper(x):return stance.net(w,beta,x)
            for x,y in zip(w,mapper(np.zeros(dim)),strict=True):np.testing.assert_array_equal(x,y)
            M=cohort.sensitivity(w,np.vstack([t['obs'][::3] for t in seq]),mapper,dim)
            self.assertGreater(np.linalg.eigvalsh(M).min(),0.)
            z=population(rng,40,0,np.zeros(dim),None,None,None,c,M)
            weights0=list(pool.map(checked_packet,[(self.data['normal'][0],232,mapper(row)) for row in z[:5]]))
        self.assertTrue(weights0[0][0]['ok'])
        self.assertLess(objective(*weights0[0],c),objective(dict(ok=False,steps=225,limit=225,clearance=.05),None,c))
        batch=weights0*16
        mu=np.zeros(dim);cov=np.eye(dim)*.023;top=d=pc=mu.copy()
        for i in range(5):
            z=population(rng,40,i,mu,cov,top,d,c,M)
            self.assertEqual(z.shape,(40,dim))
            self.assertLessEqual(np.max(np.einsum('ni,ij,nj->n',z,M,z)),c['radius']**2+1.e-8)
            mu,cov,pc,top,d,result=evolve(z,batch,mu,cov,pc,c,i)
            self.assertTrue(np.isfinite(cov).all() and np.isfinite(d).all())
        a=rank(batch[:10],c,6)
        self.assertEqual(pick([a],c),0)
        self.assertEqual(pick([a,dict(a,loss=0,hard=a['hard']+1)],dict(c,guard='recovery')),0)
if __name__=='__main__':unittest.main()
