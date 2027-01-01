from host_gate import require_worker
require_worker()
from judge import *
import unittest,copy
class Checks(unittest.TestCase):
    def setUp(self):
        self.d=L['policy']
        self.x=[]
        for i in range(24):
            v=np.tile(P['tol'],(2,1))
            self.x.append(dict(index=i,source=int(bank('dev')['source'][i]),init_hash=INITS[f'2-{i}']['init_hash'],split='dev',limit=90,cid=2,mode='bare',policy=self.d,lock=sha('inputs.lock.json'),
                elapsed_s=90,speed_m_s=.81 if i%2 else .99,lateral_m=1.,complete=True,strict=True,fall=False,first5=False,hard=False,hard_human=False,ankle_peak_deg=0,hard_force=False,
                alternating=True,both_5s=True,finite=True,single_reset=True,in_bounds=True,errors=[],nsub=108000,gait=dict(per_side=v,worst=v.max(0),strides=[60,60])))
    def score(self):return group(self.x,2,self.d)['passed']
    def test_exact(self):
        self.assertTrue(self.score())
        self.x[0]['speed_m_s']=np.nextafter(.99,2)
        self.assertRaises(ValueError,self.score)
    def test_one_side(self):
        for r in self.x:
            g=r['gait'];g['per_side'][1,0]=np.nextafter(P['tol'][0],100.)
            g['worst']=g['per_side'].max(0)
        self.assertFalse(self.score())
    def test_nan(self):
        self.x[0]['gait']['per_side'][0,0]=float('nan')
        self.assertRaises(ValueError,self.score)
    def test_duplicate(self):
        self.x[-1]=self.x[0]
        self.assertRaises(ValueError,self.score)
    def test_missing(self):
        self.x[3]['gait']['strides'][1]=0
        self.assertFalse(self.score())
    def test_mixed(self):
        self.x[3]['policy']='other'
        self.assertRaises(ValueError,self.score)
    def test_hard(self):
        self.x[5].update(hard=True,hard_human=True,strict=False,errors=['hard'])
        self.assertFalse(self.score())
    def test_scope(self):
        self.assertRaises(ValueError,allow,'A2')
        self.assertRaises(ValueError,allow,'R1_recovery','device')
        self.assertRaises(ValueError,bank,'test')
        self.assertRaises(ValueError,load,'11')
        self.assertRaises(ValueError,make,'active','dev')
        self.assertRaises(AssertionError,zero,None,[1,0])
if __name__=='__main__':unittest.main()
