from host_gate import require_worker
require_worker()
from retention_study import *
import retention_run as runner
from unittest import TestCase, main
from tempfile import TemporaryDirectory

class Verified(TestCase):
    def test_limits(self):
        runner.setup_retention()
        self.assertIs(block.PPO,Retained)
        self.assertIs(prior.optimization,search)
        self.assertIs(runner.s.recipe,runner.recipe_retention)
        self.assertIs(runner.prior.restore_contact,runner.last.prior.restore_contact)
        self.assertEqual(len(runner.module_ids()),2)
        if H in 'AB':self.assertEqual(runner.signature_retention()['retention_run.py'],sha('src/retention_run.py'))
        self.assertEqual(runner.choose_seed([],dict(balanced='ok'),2,True),'ok')
        with self.assertRaises(AssertionError):plan(None,-1)
        for level in range(4):
            v=plan(None,level)
            self.assertEqual((v['scope'],v['split'],v['mode'],v['trainable']),('A1-R','train','bare','human'))
            self.assertGreater(v['coefficient'],0.)
        with self.assertRaises(ValueError):allow('A2')
        with self.assertRaises(ValueError):bank('test')
    def test_streams(self):
        a=np.random.default_rng(44);b=np.random.default_rng(44)
        for i in range(3):
            c=Streams(a,94,i*4096)
            for j in range(4):
                np.testing.assert_array_equal(c.permutation(4096),b.permutation(4096))
                x=c.integers(0,127,size=128)
                if j==0:np.testing.assert_array_equal(x,Streams(a,94,i*4096).integers(0,127,size=128))
            self.assertEqual(a.bit_generator.state,b.bit_generator.state)
            self.assertEqual(c.count,512)
            if i==1:
                z=np.random.default_rng()
                z.bit_generator.state=a.bit_generator.state
                a=z
    def test_training_filter(self):
        valid=dict(steps=1110,limit=1110,ok=True,clearance=0.,fall=False,nsub=26640,speed=.85,drift=.035,repeated=0)
        self.assertTrue(accept(valid))
        for f in [dict(steps=1109),dict(ok=False),dict(nsub=26639),dict(fall=True),dict(speed=1.1),
                  dict(speed=.797),dict(clearance=-1.e-9),dict(drift=.61),dict(repeated=1),dict(speed=float('nan'))]:
            self.assertFalse(accept(dict(valid,**f)))
    def test_reuse_guard(self):
        v=read('queue/stride.json')
        c=settings(T/'latest.npz',v,0,27)
        with TemporaryDirectory(dir='logs') as td:
            path=Path(td);source=path/'original';source.mkdir()
            target=path/'test'
            p=source/'initial.npz';shutil.copyfile(T/'latest.npz',p)
            q=dict(spec=c,proposal=sha(p),ppo=False,checked=c['normal'][-10:]+c['hard'][4:],probe=c['normal'][-20:-10]+c['hard'][:4])
            for change in [dict(ppo=True),dict(proposal='no'),dict(checked=[0]*18),dict(probe=q['checked']),dict(spec=dict(c,split='dev')),
                            dict(spec=dict(c,mode='passive')),dict(spec=dict(c,trainable='device'))]:
                with self.assertRaises(AssertionError):link_source(source,target,dict(q,**change))
            self.assertFalse(target.exists())

if __name__=='__main__':main()
