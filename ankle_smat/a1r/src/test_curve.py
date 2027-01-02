"""Small deterministic checks for the full-stride update on enrolled workers."""
from host_gate import require_worker
require_worker()
import unittest
from tempfile import TemporaryDirectory
import curve_run as service
import curve_study as study
from curve_study import *
import curve_direction as fit
from stride_coverage import energy,support
class Curves(unittest.TestCase):
    def test_complete(self):
        rng=np.random.default_rng(193)
        for x in [rng.standard_normal((2,2,2,101)),np.ones((2,2,2,101)),np.zeros((2,2,2,101))]:
            b=fit.bands(x)
            self.assertEqual(b.shape,(2,2,2,15,2))
            y=fit.packet(b)
            np.testing.assert_allclose((x**2).mean((0,1,3))/fit.TOL**2,(y**2).sum((0,2,3)))
            np.testing.assert_allclose(fit.bands(-x)[...,0],-b[...,0])
            np.testing.assert_allclose(fit.bands(-x)[...,1],b[...,1])
            rev=fit.packet(b[:,::-1])
            np.testing.assert_allclose(rev,y*np.array([1.,-1.,1.,-1.])[:,None,None,None],atol=1.e-10)
        with self.assertRaises(AssertionError):fit.bands(x[...,:100])
        with self.assertRaises(AssertionError):fit.bands(x+np.nan)
        with self.assertRaises(AssertionError):fit.packet(x)
    def test_coherent(self):
        x=np.zeros((2,2,2,101))
        x[:,:,0,24:47]=-11.3
        x[:,:,1,0:5]=.69
        h=fit.packet(fit.bands(x))
        self.assertAlmostEqual(float(abs(h[1:]).max()),0.,places=12)
        self.assertLess(h[0,0,:,0].sum(),0.)
        z=np.r_[np.zeros(1134),h.ravel()]
        new=fit.scaled(z,2.,1.)
        expected=h.copy();expected[0,:,:,0]*=2.
        np.testing.assert_allclose(new[1134:],expected.ravel())
        self.assertTrue((new[:1134]==0.).all())
        np.testing.assert_allclose(energy(x,np.zeros_like(x))['outside'],[1.,1.])
        np.testing.assert_allclose(energy(x,np.ones_like(x))['common'],[1.,1.])
        events=np.zeros((2,250),bool)
        events[0,[60,120,180]]=True;events[1,[90,150]]=True
        sample=support(0,events,60,2.5)
        self.assertEqual(len(sample),2)
        self.assertTrue(sample[0][[0,50,100]].all())
        self.assertFalse(sample[0][[35,85]].any())
    def test_settings(self):
        for i in range(4):
            c=settings(T/'latest.npz',read('queue/stride.json'),i,55013)
            validate(c)
            self.assertEqual(c['band'],list(METHODS)[i])
        for bad in (dict(split='dev'),dict(mode='passive'),dict(epochs=90),dict(band='flexion'),dict(curves={}),dict(bins=[1]),
                    dict(curve_family='bad'),dict(curve_service='bad'),dict(curve_direction='bad'),dict(triple='bad'),dict(trainable='exo')):
            with self.assertRaises(AssertionError):validate(dict(c,**bad))
        service.setup_curve()
        self.assertIs(service.s.recipe,service.recipe_curve)
        self.assertIs(prior.optimization,study.optimization)
        with self.assertRaises(ArithmeticError):
            with study.use_curve():
                self.assertIs(study.base.inner,fit.inner)
                raise ArithmeticError()
        self.assertIs(study.base.inner,fit.local.inner)
        self.assertEqual(service.choose_seed([],dict(balanced='ok'),5,True),'ok')
        self.assertEqual(service.signature_curve(),{**service.last.signature_paired(),**service.module_ids()})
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
                return fit.evaluate_group(pool,key,z,pair,ordinary,w,beta,ref,c,Path(td))[0]
            zero=np.zeros(DIM)
            current=take('origin',[zero])[0]
            self.assertIsNotNone(current['residual'])
            self.assertEqual(len(current['residual']),1134+4*2*fit.NB*2)
            bare,aux=fit.sample((ordinary[0],306,w))
            old,unchanged=sample((ordinary[0],306,w))
            self.assertEqual(jsonstr(bare),jsonstr(old))
            np.testing.assert_array_equal(aux[0],unchanged)
            with np.load(Path(td,'origin.npz')) as f:np.testing.assert_array_equal(f['bands'][0],aux[1])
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
