"""Paired changes and strict holdout admission. Runs on enrolled A or B only."""
from host_gate import require_worker
require_worker()
import unittest
from tempfile import TemporaryDirectory
import paired_run as service
import paired_study as study
from paired_study import *
import paired_direction as fit

class Pairs(unittest.TestCase):
    def test_program(self):
        M=np.array([[2.,.5],[.5,1.]])
        for grad,constraints,point in [([4.,5.],np.eye(2),[0.,0.]),([5.,-3.],np.eye(2),[0.,-3.]),
            ([-5.,2.],np.eye(2),[-2.5,0.]),([-5.,-3.],np.eye(2),np.linalg.solve(M,[-5.,-3.])),
            ([2.,1.],np.array([[1.,1.],[-1.,-1.]]),[.5,-.5]),
            ([2.,1.],np.array([[1.,0.],[1.,0.]]),[0.,1.])]:
            x=fit.constrained(M,np.array(grad),constraints)
            np.testing.assert_allclose(x,point,atol=1.e-9)
        with self.assertRaises(AssertionError):fit.constrained(M,np.array([np.nan,1.]),np.eye(2))
    def test_directions(self):
        rng=np.random.default_rng(125)
        mat=rng.normal(size=(6,1134))
        np.testing.assert_allclose(np.linalg.norm(fit.reweight(mat,1.,1.),axis=1),np.linalg.norm(mat,axis=1))
        a=np.zeros(1134);a[8:10]=[1.,-1.];a[514]=3.;a[532]=1.;a[44]=.5
        x=fit.reweight(a,2.,3.)
        np.testing.assert_allclose(x[[8,9,514,532,44]],[0.,2.*np.sqrt(2.),2.*np.sqrt(2.),2.*np.sqrt(2.),1.5])
        M=np.eye(5);origin=np.full(5,.02);d=rng.normal(size=(20,5))
        y=fit.bound(origin,d,M,.09)
        self.assertTrue((np.linalg.norm(y,axis=1)<=.09000000001).all())
        np.testing.assert_allclose((y-origin)/np.linalg.norm(y-origin,axis=1)[:,None],d/np.linalg.norm(d,axis=1)[:,None])
    def test_agreement(self):
        def summary(x):
            rows=[]
            for j in range(18):
                err=np.array(P['tol'])*x[j if j<10 else 0]
                rows.append(dict(split='train',hash=str(j),i=j,limit=1110,steps=1110,err=err,
                    ok=True,speed=.9 if x[j if j<10 else 0] else .7,drift=.01,repeated=0))
            med=np.median([r['err'] for r in rows[:10] if good(r)],axis=0)
            return dict(all=rows,median=med,safe=sum(good(r) for r in rows[:10]),recovery=8,eligible=10,hard=0,loss=5.)
        a=summary([1.]*7+[2.,2.,0.])
        b=summary([.9]*7+[1.8,1.8,0.])
        self.assertEqual(nominations([a,b]),1)
        self.assertEqual(nominations([a,a]),0)
        for diff in (dict(recovery=7),dict(hard=1),dict(eligible=9)):
            self.assertEqual(nominations([a,dict(b,**diff)]),0)
        swapped=summary([.91]*7+[0.,0.,.85])
        match=agreement(a,swapped)
        self.assertFalse(match['eligible'])
        self.assertEqual(match['lost'],[7,8]);self.assertEqual(match['added'],[9])
        for diff in (dict(split='dev'),dict(hash='other'),dict(i=44),dict(limit=3)):
            with self.assertRaises(AssertionError):agreement(a,dict(b,all=[dict(b['all'][0],**diff)]+b['all'][1:]))
    def test_accept(self):
        def row(loss,a,b,safe=2):
            x=np.array(P['tol']);x[1]*=a;x[3]*=b
            return dict(value=loss,real=dict(median=x,n=2,valid=2,hard=0,safe=safe),residual=np.zeros(1134))
        origin=row(5.,1.,1.);bad=[row(3.,.9,1.1),row(3.,1.1,.9),row(6.,.91,.91),row(3.,.9,.9,1)]
        self.assertEqual(fit.choose(origin,bad),-1)
        self.assertEqual(fit.choose(origin,bad+[row(4.,.98,.97)]),4)
    def test_family(self):
        c=settings(T/'latest.npz',read('queue/stride.json'),0,55013)
        for i in range(4):validate(settings(T/'latest.npz',read('queue/stride.json'),i,55013))
        for bad in (dict(split='dev'),dict(mode='passive'),dict(epochs=90),dict(variant='knee'),dict(paired={}),
            dict(cache='other'),dict(direction='bad'),dict(outer='bad'),dict(triple='bad'),dict(focus='feedback'),dict(trainable='exo')):
            with self.assertRaises(AssertionError):validate(dict(c,**bad))
        service.setup_paired()
        self.assertIs(service.s.recipe,service.recipe_paired)
        self.assertIs(prior.optimization,study.optimization)
        self.assertIs(study.inner,fit.inner)
        self.assertIs(study.nominations.__globals__['select'],fit.select)
        self.assertEqual(service.choose_seed([],dict(balanced='ok'),5,True),'ok')
        self.assertEqual(service.signature_paired(),{**service.last.signature_joint(),**service.module_ids()})
    def test_real_starts(self):
        v=read('queue/stride.json');path=T/'latest.npz';w=weights(path)
        c=settings(path,v,0,805619);ref=templates()
        launch=v['normal'][27:39];ids=[i for i in c['normal'][:-20] if i not in launch][:8]
        with TemporaryDirectory(dir='work') as td,concurrent.futures.ProcessPoolExecutor(2,mp_context=multiprocessing.get_context('fork'),initializer=init_worker) as pool:
            samples=list(pool.map(serialize_sweep,[(i,306,w,True) for i in ids]))
            beta,info,x=response_basis(w,[d for r,d in samples if r['ok']],c)
            M=cf.sensitivity(w,x,lambda z:apply(w,beta,z),DIM)
            docs=[d for d in capture(pool,w,launch) if d['admitted']]
            local=list(pool.map(match,[(d,w,ref,112) for d in docs]))
            normal=list(pool.map(sample,[(i,306,w) for i in ids]))
            anchors,control=filter_inputs(docs,local,normal)
            rng=np.random.default_rng(27);pair,ordinary=next(panels(anchors,control,rng,1))
            def take(key,z):
                return evaluate_group(pool,key,z,pair,ordinary,w,beta,ref,c,Path(td))[0]
            zero=np.zeros(DIM)
            current=take('origin',[zero])[0]
            self.assertIsNotNone(current['residual'])
            nxt,velocity,scale,report=fit.step_search(take,current,rng,1,M,zero,.024,c)
            self.assertEqual(len(report['scores']),32)
            self.assertFalse(report['fallback'])
            self.assertTrue((fit.observed(nxt)<=fit.observed(current)).all())
            self.assertLessEqual(nxt['value'],current['value'])
            self.assertEqual(nxt['real']['hard'],0)
            self.assertGreaterEqual(nxt['real']['safe'],current['real']['safe'])
            self.assertTrue(np.isfinite(velocity).all() and .009<=scale<=.15)
            with np.load(Path(td,'fit.npz')) as z:params=z['coeff']
            self.assertEqual(params.shape,(8,DIM))
            self.assertEqual(len(take('fit',params)),8)
            print('physical substeps in direction probes',sum(sum(r.get('nsub',r.get('sub')) for r in read(Path(td,k+'.json'))['rows']) for k in ['origin','fit','plus']))
if __name__=='__main__':unittest.main()
