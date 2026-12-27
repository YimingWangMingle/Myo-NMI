"""Unit tests for the offline relay, verified backups, and supervisor decisions."""
import tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import h1bridge as b, h1archive as a
class Workflow(unittest.TestCase):
    def test_tie(self):
        base=dict(n=24,passed=22,bad=0,completed=23,med=.7,p90=.9,error=.05)
        candidates=[dict(score=base,host=h,inputs='fingerprint',sha='policy') for h in ('B','A')]
        self.assertIsNone(b.pick([None]+[dict(candidates[0],score=dict(base,bad=1))]))
        self.assertIsNone(b.pick([dict(candidates[0],score=dict(base,passed=21))]))
        winner=b.pick(candidates)
        self.assertEqual(winner['host'],'A')
        v=dict(candidates[0],agreement=True,confirmed=True)
        self.assertTrue(b.agreement(winner,v))
        for key,val in [('inputs','different'),('agreement',False),('host','A'),('sha','changed')]:
            self.assertFalse(b.agreement(winner,dict(v,**{key:val})))
        def status(h):
            return dict(host=h,inputs='fingerprint',stage='waiting',candidate_meta=candidates[int(h=='A')],
                current=base,best=winner,added=65536,inbox=None,live=False,hold=False,verdict_meta=v if h=='B' else None)
        with tempfile.TemporaryDirectory() as d,patch.object(b,'O',Path(d)),patch.object(b,'send') as sent:
            with patch.object(b,'poll',side_effect=lambda h:None if h=='B' else status(h)):
                self.assertFalse(b.cycle())
                sent.assert_not_called()
            with patch.object(b,'poll',side_effect=status):
                self.assertTrue(b.cycle())
                self.assertEqual(sorted(c.args[0] for c in sent.call_args_list if c.args[1]=='confirm'),['A','B'])
                self.assertTrue((b.O/'confirmed.json').exists())
    def test_checksum(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            f=p/'small'
            f.write_text('test\n')
            m=p/'SHA256SUMS';m.write_text(b.digest(f)+'  small\n')
            expected=dict(digest=b.digest(m),count=1)
            self.assertEqual(a.verify(p,p/'cache',expected,False),1)
            f.write_text('fake\n')
            with self.assertRaises(ValueError):a.verify(p,p/'cache',expected,True)
if __name__=='__main__':unittest.main()
