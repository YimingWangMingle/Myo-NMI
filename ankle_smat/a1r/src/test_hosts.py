"""Run negative host tests only on an already authenticated worker."""
from host_gate import require_worker
require_worker()
import host_gate as gate
from unittest import TestCase,main
from unittest.mock import patch
class ActualWorker(TestCase):
    def test_allocation(self):
        self.assertEqual(require_worker(),gate.os.environ['H'])
        original=gate.os.sched_getaffinity(0)
        with patch.object(gate.os,'sched_getaffinity',return_value=set()),self.assertRaises(SystemExit):require_worker()
        self.assertEqual(original,gate.os.sched_getaffinity(0))
    def test_macos(self):
        for h in 'AB':
            with patch.dict(gate.os.environ,{'H':h}),patch.object(gate.sys,'platform','darwin'),self.assertRaises(SystemExit):
                require_worker()
    def test_mismatch(self):
        role=require_worker()
        wrong='B' if role=='A' else 'A'
        with self.assertRaises(SystemExit):require_worker(wrong)
        with patch.dict(gate.os.environ,{'H':wrong}),self.assertRaises(SystemExit):require_worker()
        with patch.dict(gate.os.environ,{'H':'Mac'}),self.assertRaises(SystemExit):require_worker()
        with patch.object(gate,'identity',return_value='a different boot'),self.assertRaises(SystemExit):require_worker()
        with patch.object(gate.time,'time',return_value=1.e12),self.assertRaises(SystemExit):require_worker()
        self.assertEqual(require_worker(),role)
if __name__=='__main__':main()
