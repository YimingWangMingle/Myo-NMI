from host_gate import require_worker
require_worker()
import unittest
from unittest.mock import patch
from contextlib import nullcontext
import handover_audit as a
class Audit(unittest.TestCase):
    def test_active(self):
        original=a.monitor_api.allowed
        try:
            with patch.object(a,'running',return_value=False),patch.object(a,'lock',return_value=nullcontext()),patch.object(a,'pending',return_value=True),patch.object(a.monitor_api,'monitor') as m:
                a.go();m.assert_called_once_with()
                self.assertIs(a.monitor_api.allowed,a.pending)
        finally:a.monitor_api.allowed=original
    def test_idle(self):
        with patch.object(a,'pending',return_value=False),patch.object(a.monitor_api,'monitor') as m:
            a.go();m.assert_not_called()
if __name__=='__main__':unittest.main()
