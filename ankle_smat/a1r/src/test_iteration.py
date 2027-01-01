from host_gate import require_worker
require_worker()
import unittest
from recovery import *
from selector import *
from block import *
class TestSearch(unittest.TestCase):
    def test_reset(self):
        e=sim()
        for i in [26,63,64,75,82,87,93]:
            with self.assertRaises(AssertionError):base_start(i,'bare')
        restore(e,9);self.assertIs(e.bank,bank('train'))
    def test_deterministic(self):
        pars=np.zeros((2,12));args=(14,'bare',pars,25,25,T/'latest.npz',False)
        x=branch(args);y=branch(args)
        self.assertEqual(x['loss'],y['loss'])
        self.assertEqual(x['steps'],600)
    def test_approval(self):
        rows=[]
        for i,values in enumerate([(21,2,5.),(18,1,4.),(17,1,6.)]):
            n,h,r=values
            rows.append(dict(candidate=str(i),score=dict(strict=n,hard=h,early=[],invalid_state=0,ratio=[r]*7,missing=[])))
        best=choose(rows)
        self.assertEqual(set(best['front']),{'0','1'});self.assertEqual(best['stable'],'0')
        self.assertEqual(best['safest'],'1')
        self.assertFalse('passed' in best)
    def test_scope(self):
        with self.assertRaises(ValueError):allow('A2')
        with self.assertRaises(ValueError):allow('R1_recovery','exo')
        with self.assertRaises(ValueError):bank('formal')
        with self.assertRaises(AssertionError):proposal('R1_recovery','bare','joint',4,T/'latest.pt',[1],[2],'bad','bad')
    def test_deterministic_passive(self):
        e=make('passive','train');e.reset(0);l=type('Proxy',(),{'e':e})()
        u=load()[1].actor(weights(T/'latest.npz'),obs(e))
        integrate(l,u,np.zeros(2))
        r=simulate(5,0,seconds=.02,split='train')
        self.assertEqual(r['nsub'],24)
        self.assertEqual(e.d.time,r['elapsed_s'])
        self.assertEqual(e.d.qpos[e.x]-e.x0,r['forward_m'])
if __name__=='__main__':unittest.main()
