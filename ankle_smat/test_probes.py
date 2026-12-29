import unittest,tempfile
from complete_probes import *
class ProbeTests(unittest.TestCase):
    def test_isolation(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for key in ('a','b','c','f'):(root/key).mkdir()
            (root/'a/00.json').write_text('{}')
            jobs=[dict(id=k,improved=k!='b',policy='old' if k in ('a','c') else k,mode='bare') for k in 'acbfz']
            q=dict(best={'bare':dict(id='f')},jobs=jobs)
            r=list(unfinished(q,'A',root,lambda k,h:True))
            self.assertEqual(set(x[3] for x in r),{'c'})
            self.assertEqual(len(r),96*3)
            q['jobs'].pop(1)
            r=list(unfinished(q,'A',root,lambda k,h:True))
            self.assertEqual(len(r),96*3-1)
            self.assertNotIn((0,'bare','a','a','old'),r)
            self.assertEqual(list(unfinished(q,'A',root,lambda k,h:False)),[])
            self.assertEqual(list(unfinished(q,'B',root,lambda k,h:True)),[])
    def test_priority(self):
        v=dict(time=65,free_MiB=4200,utilization=.82,remaining=0)
        self.assertEqual(allowance(v,{},{},8,0,73),2)
        self.assertEqual(allowance(v,{},{},8,7,73),8)
        for arg in [dict(remaining=2),dict(time=-100),dict(free_MiB=900)]:
            self.assertEqual(allowance(dict(v,**arg),{},{},8,1,73),0)
        self.assertEqual(allowance(v,{'available':1},{},8,2,73),0)
        self.assertEqual(allowance(v,{},dict(secondary_pending=1),8,2,73),0)
if __name__=='__main__':unittest.main()
