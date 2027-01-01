"""Protected release evidence, charge to the correct action block and identical replay."""
from host_gate import require_worker
require_worker()
from unittest import TestCase,main
from tempfile import TemporaryDirectory
import impact_run as service
from impact_study import *

class Transfer(TestCase):
    def setUp(self):
        self.path=T/'latest.npz'
        self.v=read('queue/stride.json')
        self.c=settings(self.path,self.v,0,98305)
        service.setup_impact()
    def test_scope(self):
        validate(self.c)
        self.assertIs(service.s.recipe,service.recipe_impact)
        self.assertIs(prior.optimization,optimization)
        self.assertIs(block.PPO,prior.DeepLearner)
        self.assertIs(service.prior.restore_contact,service.last.prior.restore_contact)
        self.assertEqual(len(service.module_ids()),10)
        self.assertEqual(service.choose_seed([],dict(balanced='ok'),2,True),'ok')
        for bad in [dict(epochs=160),dict(window=0),dict(count=99),dict(mode='mass'),dict(split='dev'),
                dict(trainable='exo'),dict(signals={}),dict(hard=[51]),dict(frames=10),dict(family='drift'),dict(radius=1.),dict(example=''),dict(offset=8),dict(observed=-1.),dict(basis='')]:
            with self.assertRaises(AssertionError):validate(dict(self.c,**bad))
        with self.assertRaises(ValueError):allow('A2')
        with self.assertRaises(ValueError):bank('test')
        with self.assertRaises(AssertionError):sample((-3,270,None))
        if H in ('A','B'):self.assertEqual(service.signature_impact()['impact_basis.py'],sha('src/impact_basis.py'))
    def test_evidence(self):
        a,dz,sides=evidence()
        self.assertEqual(len(sides),12)
        np.testing.assert_array_equal(a[:,0,0],a[:,1,0])
        np.testing.assert_allclose(mask_by_phase().sum(1),1.)
        for i,side in enumerate(sides):
            corr=excitation(np.arange(36),np.full(36,side),dz)
            np.testing.assert_allclose(a[i,1,:,67:93],np.clip(a[i,1,:,93:].astype('f')+corr,-1.,1.),atol=1.e-7)
        np.testing.assert_array_equal(directions(1)[:,1::13],0.)
        z=np.array([-9.,0.,7.,2.,2.])
        p=inverse(z,np.array([.8,-.9,-.2,0.,.5]),.58)
        self.assertTrue(p[0]>0 and p[1]<0 and p[2]<0 and abs(p[3])<=4*np.finfo(float).eps and p[4]>0)
        self.assertTrue(abs(p).max()<=2.8)
        self.assertEqual(len(service.direct_store.expected()),48)
        self.assertIs(previous.recruitment,fit_grid)
        with self.assertRaises(ValueError),adaptation():
            self.assertIs(previous.recruitment,fit_basis)
            self.assertIs(previous.nominate,nominate)
            previous.validate(self.c)
            raise ValueError()
        self.assertIs(previous.recruitment,fit_grid)
    def test_storage(self):
        t=service.direct_store
        data=dict(scope='A1-R',host='A',candidate='a',policy='b',transfer='t',files={'x':'abc'},verified=['Mac','B'])
        self.assertTrue(t.receipt(data,data))
        for bad in [dict(verified=['Mac']),dict(files={'x':'bad'}),dict(candidate='b'),dict(scope='A2'),dict(policy='')]:
            self.assertFalse(t.receipt(dict(data,**bad),data))
        with TemporaryDirectory(dir='logs') as tmp:
            source=Path(tmp)/'fresh';d=Path(tmp)/'output'
            source.mkdir()
            for f in ['scores.json','evidence.npz']:(source/f).write_bytes(f.encode())
            t.commit(source,d,{'evidence.npz'})
            self.assertFalse((d/'evidence.npz').exists())
            t.commit(source,d,set())
            self.assertEqual(sha(d/'evidence.npz'),sha(source/'evidence.npz'))
            (source/'evidence.npz').write_bytes(b'changed')
            with self.assertRaises(AssertionError):t.commit(source,d,set())
            self.assertEqual((d/'evidence.npz').read_bytes(),b'evidence.npz')
    def test_filters(self):
        z=np.zeros((3,len(sw.SERIES),18))
        z[:,0,6:]=.8;z[:,1,6:]=.1;z[:,2,6:]=1.
        z[1,1,6:11]=.5;z[2,1,6:12]=.2
        x=sw.metrics(z)
        np.testing.assert_array_equal(x[:,0],[220.]*3)
        np.testing.assert_array_equal(x[:,1],[0.,100.,0.])
        np.testing.assert_allclose(x[:,2],[22.,62.,34.])
        p=signals_at(np.random.default_rng(65).random((16,2)),.013)
        np.testing.assert_allclose(p.sum(2),1.)
        self.assertTrue(np.isfinite(p).all())
        self.assertIsNone(cell(dict(loss=0.)))
        bad=dict(ok=False,steps=220,limit=260,clearance=-1.e-5)
        self.assertGreater(grade_packet(bad,None,self.c),205.)
        base=dict(safe=9,eligible=10,recovery=5,loss=2.,hard=0,median=None)
        self.assertEqual(nominate([base,dict(base,loss=.1,hard=1),dict(base,safe=5,loss=0.),dict(base,loss=.85)]),3)
    def test_replay(self):
        w=weights(self.path);c=self.c
        ids=c['normal'][:6]
        with TemporaryDirectory(dir='logs') as tmp,concurrent.futures.ProcessPoolExecutor(2,mp_context=multiprocessing.get_context('fork'),initializer=init_worker) as pool:
            seq=list(pool.map(serialize_sweep,[(i,264,w,True) for i in ids]))
            valid=[x for r,x in seq if r['ok']]
            beta,fit,X=fit_basis(w,valid,c)
            zero=np.zeros(DIM);mat=cf.sensitivity(w,X[::4],lambda z:apply(w,beta,z),DIM)
            for a,b in zip(apply(w,beta,zero),w,strict=True):np.testing.assert_array_equal(a,b)
            self.assertEqual(beta.shape,(104,26,129))
            dest=Path(tmp);query=[zero,zero]
            g,ns,steps=acquire(pool,dest,'original',w,beta,query,ids,264,c)
            other,n,m=acquire(None,dest,'original',w,beta,query,ids,264,c)
            self.assertEqual((ns,steps),(n,m));self.assertLessEqual(ns,264*24*len(ids))
            for (r,d),(u,y) in zip(seq,g[0],strict=True):
                for key in ['hash','i','nsub','clearance','speed','fall','drift','err','steps']:
                    np.testing.assert_array_equal(r[key],u[key])
            with self.assertRaises(AssertionError):acquire(None,dest,'original',w,beta,query,ids,265,c)
            with self.assertRaises(AssertionError):acquire(None,dest,'invalid',w,beta,query,c['normal'][-1:],264,c)
            eligible=[(r,y) for r,y in g[0] if cell(with_cost(zero,[(r,y)],c)) is not None]
            self.assertTrue(eligible)
            r,y=eligible[0]
            self.assertEqual(len(residuals(r,y,c)),310)
            self.assertEqual(fit["impact"]["clean"],12)
            book={};base=with_cost(zero,[(r,y)],c);add(book,base)
            def take(key,z):
                self.assertEqual(len(z),20 if key=='sample' else 12)
                self.assertTrue(np.isfinite(z).all())
                return [[(r,y)]]*len(z)
            v,a,info=evolution(take,book,c,np.random.default_rng(7),2,mat,zero,.032)
            self.assertEqual(info['loss'],info['initial'])
            self.assertIs(frontiers(book)[0],base)
            trace,leaders=search_panel(0,book,lambda key,j,z:take(key,z),c,np.random.default_rng(9),mat)
            self.assertTrue(all(t['applied']==-1 and not t['improved'] for t in trace))
            np.testing.assert_array_equal(leaders[0]['parameters'],zero)
            self.assertEqual(len(book),1)
            self.assertEqual(frontiers(book)[0]['loss'],base['loss'])
            self.assertEqual(summarize(g[0])['valid'],summarize(other[1])['valid'])
            self.assertTrue(np.isfinite(report([(r,y)]*14,c)['loss']))
if __name__=='__main__':main()
