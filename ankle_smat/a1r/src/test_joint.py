"""Verify causal event replay, exact checkpoint restoration, selection limits and worker enrollment."""
from host_gate import require_worker
require_worker()
import unittest
from tempfile import TemporaryDirectory
import joint_run as service
from joint_study import *
class Joint(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.v=read('queue/stride.json');cls.actor=T/'latest.npz'
        cls.c=settings(cls.actor,cls.v,0,4339)
        service.setup_joint()
    def test_scope(self):
        for j in range(4):validate(settings(self.actor,self.v,j,4339))
        self.assertIs(service.s.recipe,service.recipe_joint)
        self.assertIs(prior.optimization,optimization)
        self.assertEqual(service.choose_seed([],dict(balanced='reset'),17,True),'reset')
        self.assertIs(block.PPO,prior.DeepLearner)
        self.assertEqual(len(service.module_ids()),5)
        self.assertEqual(service.signature_joint()['joint_response.py'],sha('src/joint_response.py'))
        c=self.c
        for bad in [dict(split='dev'),dict(mode='passive'),dict(trainable='exo'),dict(branch_steps=11),dict(epochs=0),
                    dict(steer=0.),dict(micro=17.),dict(outer='other'),dict(reference='x'),dict(hard=[]),
                    dict(normal=[c['normal'][0]]*77),dict(target='x'),dict(triple='wrong'),dict(ancestor='wrong')]:
            with self.assertRaises(AssertionError):validate(dict(c,**bad))
        with self.assertRaises(ValueError):allow('A2')
        with self.assertRaises(ValueError):bank('formal')
    def test_nonregression(self):
        base=dict(safe=9,eligible=10,hard=0,recovery=7,median=np.asarray(P['tol'])*2,loss=6.)
        better=dict(base,median=P['tol'],loss=2.)
        for bad in [dict(hard=1),dict(recovery=6),dict(eligible=9),dict(safe=8),dict(median=None)]:
            self.assertEqual(nominations([base,dict(better,**bad)]),0)
        self.assertEqual(nominations([base,better]),1)
    def test_paired(self):
        w=weights(self.actor);c=self.c;ref=templates()
        launch=self.v['normal'][27:39]
        ids=[i for i in c['normal'][:-20] if i not in launch][:8]
        with TemporaryDirectory(dir='work') as td,concurrent.futures.ProcessPoolExecutor(2,mp_context=multiprocessing.get_context('fork'),initializer=init_worker) as pool:
            samples=list(pool.map(serialize_sweep,[(i,306,w,True) for i in ids]))
            beta,info,x=response_basis(w,[d for r,d in samples if r['ok']],c)
            self.assertLessEqual(info['side_new'],info['side_old']+1.e-7)
            self.assertEqual(info['impact']['clean'],12)
            z=np.zeros(DIM)
            for a,b in zip(w,apply(w,beta,z),strict=True):np.testing.assert_array_equal(a,b)
            docs=[d for d in capture(pool,w,launch) if d['admitted']]
            local=list(pool.map(match,[(d,w,ref,112) for d in docs]))
            normal=list(pool.map(sample,[(i,306,w) for i in ids]))
            anchors,control=filter_inputs(docs,local,normal)
            self.assertEqual(set(u['side'] for u in anchors),{0,1})
            self.assertGreaterEqual(len(control),2)
            pair,ordinary=next(panels(anchors,control,np.random.default_rng(77),1))
            self.assertFalse(set(ordinary)&set(d['i'] for d in pair))
            def score(workers,label,**kwargs):
                return evaluate_group(workers,label,[z],kwargs.get('pair',pair),kwargs.get('ids',ordinary),w,beta,ref,c,Path(td))
            a,n,m=score(pool,'first')
            b,j,k=score(None,'first')
            self.assertEqual((n,m),(j,k));self.assertEqual(a[0]['value'],b[0]['value'])
            self.assertTrue(np.isfinite(a[0]['value']))
            self.assertEqual(a[0]['residual'].shape,(1134,))
            np.testing.assert_array_equal(a[0]['residual'],b[0]['residual'])
            before={r['i']:u for r,u in local if r['valid']}
            np.testing.assert_allclose(a[0]['residual'][:514],np.concatenate([before[d['i']] for d in pair])*c['micro'],atol=1.e-10,rtol=1.e-10)
            with self.assertRaises(AssertionError):score(None,'bad',pair=[dict(pair[0],split='dev'),pair[1]])
            with self.assertRaises(AssertionError):score(None,'bad',ids=c['normal'][-2:])
            with self.assertRaises(AssertionError):score(None,'bad',pair=pair[:1]*2)
            (Path(td)/'first.npz').write_bytes(b'broken temporary test fixture')
            with self.assertRaises(AssertionError):score(None,'first')
if __name__=='__main__':unittest.main()
