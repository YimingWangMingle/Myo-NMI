import unittest
from sustain import begin,decide,fresh

def example():
    b=dict(id='chosen',repairs=['startup','focus_starts'])
    return dict(role='A',mode='bare',needs_audit=True,loading_done=True,best={'bare':b},complete=False,next_id=5,
                jobs=[dict(id='chosen',mode='bare',changed=b['repairs'],init='older',performance=dict(startup_falls=3,gait=False))])
class Test(unittest.TestCase):
    def test_open(self):
        for change in (dict(role='B'),dict(complete=True),dict(needs_audit=False),dict(sustain_done=True),dict(mode='mass')):
            with self.assertRaises(ValueError):begin(dict(example(),**change))
    def test_no_replay(self):
        q=example();q['jobs'].append(dict(q['jobs'][0],id='another',init='chosen'))
        self.assertRaises(ValueError,begin,q)
    def test_diagnosis(self):
        q=example();begin(q)
        for i in range(6):
            label,src,keys=decide(q)
            self.assertTrue(fresh(q,src,keys))
            self.assertEqual(label,['continue','continue','continue','revisit','stratify','gait'][i])
            if label!='continue':
                self.assertEqual(src,'chosen')
                self.assertEqual(keys[:-1],q['best']['bare']['repairs'])
                q['sustain_tested'].append(label)
            q['jobs'].append(dict(id=str(i),mode='bare',init=src,changed=keys,improved=False,rollback=i==2))
            q['stalls']=(i+1)%3
            q['next_id']+=1
        self.assertIsNone(decide(q))
    def test_advance(self):
        q=example();begin(q)
        q['next_id']+=1
        q['jobs'].append(dict(id='new',mode='bare',init='chosen',changed=q['repairs'],improved=True))
        q['best']['bare']['id']='new'
        self.assertEqual(decide(q),('continue','new',q['repairs']))
        q['next_id']=q['sustain_start']+12
        self.assertIsNone(decide(q))
if __name__=='__main__':unittest.main()
