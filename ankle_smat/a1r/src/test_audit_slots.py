"""Only eligible, low-priority diagnostic pools may be restricted by the throughput monitor."""
from host_gate import require_worker
require_worker()
from unittest import TestCase,main
import time,os
from audit_slots import eligible,width,window,worker
class SlotTests(TestCase):
    def test_exclusion(self):
        yes=[b'-B',b'src/verify_idle.py']
        self.assertTrue(eligible(yes))
        for x in (b'src/impact_run.py',b'src/joint_run.py'):
            self.assertTrue(eligible([b'-B',x,b'transition']))
            self.assertFalse(eligible([b'-B',x]))
            self.assertFalse(eligible([b'-B',x,b'--resume',b'--stop-after',b'A1-R']))
        for x in (b'src/grid_run.py',b'src/ppo.py',b'src/repeated_exchange.py',b'src/local.py',b'src/wear.py'):
            self.assertFalse(eligible([b'-B',x,b'transition']))
            self.assertFalse(eligible([b'-B',x]))
        self.assertIsNone(worker(os.getpid()))
    def test_capacity(self):
        stats=dict(foreground=5.,jobs=8,audit=1.86,wait=2.8)
        info=dict(job='search',at=time.time())
        self.assertEqual(width(stats,8,info,[.98,.99],8),2)
        self.assertEqual(width(stats,1,info,[.93,.92],8),2)
        self.assertEqual(width(stats,1,dict(info,at=0.),[.99,.97],8),8)
        self.assertEqual(width(stats,1,dict(info,job='ppo'),[.99,.97],8),8)
        self.assertEqual(width(dict(stats,jobs=4),1,info,[.99,.97],8),8)
    def test_meter(self):
        a={5:('train',10,1),6:('audit',2,5)}
        b={5:('train',34,5),6:('audit',17,20),7:('train',1,1)}
        self.assertEqual(window(a,b,30.),dict(jobs=1,foreground=.8,audit=.5,wait=.1333))
if __name__=='__main__':main()
