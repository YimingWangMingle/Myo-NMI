"""Check the numeric reward after the whole decision is assembled, including ticket insertion."""
from host_gate import require_worker
require_worker()
from unittest import TestCase,main,mock
from pathlib import Path
import tempfile
import numpy as np
import stance_run as stage
import stance_bridge as bridge
class RewardFields(TestCase):
    def test_after_authorization(self):
        data=stage.read('queue/stride.json')
        weights=stage.W['base_reward_weights']
        init=stage.T/'latest.npz'
        prior=stage.proposal('R1_recovery','bare','gait',123,init,data['legal'],data['hard'],'standard','control')
        # Replace only the host and prior-disk dependencies. Keep the real proposal and reward builder.
        with tempfile.TemporaryDirectory(dir='logs') as d:
            parent=Path(d,'candidates','control')
            parent.mkdir(parents=True)
            stage.put(parent/'config.json',prior)
            (parent/'latest.npz').write_bytes(init.read_bytes())
            (parent/'latest.pt').write_bytes(b'identity-only')
            q=Path(d,'queue')
            q.mkdir()
            for k in ['stability','sustained','stride','stance']:
                stage.put(q/(k+'.json'),dict(name=k,scope='unit test'))
            rows=[dict(change='standard',candidate='control',sha=stage.sha(init),score=dict(mode='bare'))]
            for h in stage.H:
                with mock.patch.multiple(stage,OUT=Path(d),Q=q,H=h,permit_stance=lambda:None,verify=lambda:data,
                        parent_stance=lambda *args:'control',classify=lambda p:{}),mock.patch.object(stage.s,'analysis',return_value=(None,dict(balanced='control'),0,None)),mock.patch.multiple(bridge,permit_fixed=lambda:None,Q=q):
                    r=bridge.recipe_fixed(None,1,rows)
                c=r['config']
                self.assertAlmostEqual(c['stance']*np.float64(.5),weights['stance']*.5)
                self.assertEqual(c['stance_ticket'],stage.sha(q/'stance.json'))
                self.assertEqual(c['sustained'],stage.sha(q/'sustained.json'))
                self.assertEqual(c['stage'],'R1_recovery' if h=='A' else 'R2_gait')
                self.assertEqual(c['steps'],253952)
                self.assertEqual(c['stride']['split'],'train')
                for k in weights:
                    if not k.startswith('exo') and k!='saturation':self.assertTrue(np.isfinite(c[k]))
    def test_mismatched_digest(self):
        with self.assertRaises(AssertionError):bridge.numeric(dict(mode='bare',change='stance_bend',stance='x'*64),'z'*64,'f'*64)
if __name__=='__main__':main()
