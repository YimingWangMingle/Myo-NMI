"""Regression checks for the held-out return format, signed amendment and substep accounting."""
from host_gate import require_worker
h=require_worker()
import unittest,tempfile,inspect,ast
import joint_study as first
import joint_account as fixed
from basis import T,Path,np,sha,read,arr,bank
def count_loops(fn):
    tree=ast.parse(inspect.getsource(fn))
    return [type(n.target).__name__ for n in ast.walk(tree) if isinstance(n,ast.comprehension)
               and isinstance(n.iter,ast.Name) and n.iter.id=='proof']
class Recover(unittest.TestCase):
    def test_count(self):
        rows=[dict(i=i,split='train',steps=100+i,nsub=2400+i*24,limit=1110) for i in range(18)]
        self.assertEqual(fixed.totals(rows),(46872,1953))
        for bad in [rows[:-1],rows[:17]+[rows[0]],rows[:17]+[dict(rows[-1],split='dev')]]:
            with self.assertRaises(AssertionError):fixed.totals(bad)
        if Path('src/paired_study.py').is_file():
            import paired_study
            self.assertEqual(count_loops(paired_study._execute),['Name','Name'])
        legacy=sha('src/joint_study.py')=='50f44970f3b2e5c35a79bc0f053920fd83fc53dc1c184b445721a65d851a653f'
        self.assertEqual(count_loops(first.optimization),['Tuple','Tuple'] if legacy else ['Name','Name'])
        self.assertFalse('Tuple' in count_loops(fixed.optimization))
    def test_disk_contract(self):
        i=read('queue/stride.json')['normal'][0]
        w=first.weights(T/'latest.npz')
        with tempfile.TemporaryDirectory(dir='work') as tmp:
            p=Path(tmp)/f'{i:02d}.npz'
            r=fixed.verified_sweep((i,230,w,str(p)))
            self.assertIsInstance(r,dict)
            self.assertEqual(r['hash'],arr(bank('train')['state'][i]))
            self.assertEqual(r['archive'],sha(p))
            again=fixed.verified_sweep((i,230,None,str(p)))
            for k in ('nsub','steps','i','archive','trace','hash'):self.assertEqual(again[k],r[k])
            with self.assertRaises(AssertionError):fixed.verified_sweep((i,240,None,str(p)))
            print('disk sweep',h,i,r['nsub'],flush=True)
    def test_binding(self):
        self.assertEqual(fixed.signature()['joint_account.py'],sha('src/joint_account.py'))
        self.assertEqual(fixed.original_setup, fixed.entry.setup_joint)
        self.assertEqual(fixed.prior,first.prior)
        fixed.setup_patched()
        self.assertIs(first.prior.optimization,fixed.optimization)
        self.assertIs(fixed.entry.ppo.signature,fixed.signature)
        self.assertIs(fixed.entry.block.signature,fixed.signature)
if __name__=='__main__':unittest.main()
