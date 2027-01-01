"""Check the current dispatch chain on both authenticated workers, using existing replay evidence."""
from host_gate import require_worker
require_worker()
import paired_run as service
import paired_study as study
from paired_study import *
import unittest
class Lineage(unittest.TestCase):
    def test_handoff(self):
        check()
        self.assertTrue(Path('logs/test-paired-1.log').read_text().strip().endswith('OK'))
        self.assertTrue(Path('logs/test-joint-confirmed.log').read_text().strip().endswith('OK'))
        service.last.permit_joint()
        self.assertEqual(service.last.module_ids(),read(Q/'joint.json')['source'])
        self.assertEqual(service.signature_paired(),{**service.last.signature_joint(),**service.module_ids()})
        service.setup_paired()
        self.assertIs(service.s.recipe,service.recipe_paired)
        self.assertIs(prior.optimization,study.optimization)
        self.assertIs(service.block.validate_candidate,service.direct_store.evaluate_new if H=='A' else service.direct_store.original)
        self.assertEqual(read('queue/grid.json')['force'],sha(REF))
        self.assertEqual(len(service.direct_store.expected()),48)
        self.assertEqual(H,require_worker())
    def test_owner(self):
        # Only inspect the existing selected snapshot. Do not issue a new job or take an optimizer lock.
        assert read('state.json')['stage']=='R1_R2'
        rows=sorted([read(f) for f in Path('output/registry').glob('*.json')],key=lambda y:y['time'])
        from selector import choose
        front=choose(rows)
        key=service.choose_seed(rows,front,0,True)
        item=next(v for v in rows if v['candidate']==key)
        p=OUT/'candidates'/key/'latest.npz'
        self.assertEqual(sha(p),item['sha'])
        self.assertEqual(item['cid'],2)
        self.assertEqual(item['trained']['actual'],253952)
        c=settings(p,read(Q/'stride.json'),0,76361)
        self.assertEqual(c['parent'],item['sha'])
        self.assertEqual(c['mode'],'bare')
        self.assertEqual(c['split'],'train')
        validate(c)
if __name__=='__main__':unittest.main()
