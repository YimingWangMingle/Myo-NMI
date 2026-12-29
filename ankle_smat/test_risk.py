import unittest
from risk_audit import controls,free_workers
class Test(unittest.TestCase):
    def test_unique(self):
        q=dict(jobs=[dict(policy=k,improved=w,mode=m) for k,w,m in [
            ('h1',True,'bare'),('h2',False,'bare'),('h3',False,'passive'),
            ('h1',False,'bare'),('h2',False,'bare'),('h4',False,'bare')]])
        self.assertEqual([r['policy'] for r in controls(q,'bare')],['h4','h2'])
        self.assertEqual([r['policy'] for r in controls(q,'passive')],['h3'])
    def test_throttle(self):
        self.assertEqual(free_workers(0,.81,8,3500),2)
        self.assertEqual(free_workers(2,.999,8,4000),1)
        self.assertEqual(free_workers(0,0.,8,5000),8)
        self.assertEqual(free_workers(4,.82,8,1900),0)
        self.assertEqual(free_workers(0,.99,8,3600),0)
if __name__=='__main__':unittest.main()
