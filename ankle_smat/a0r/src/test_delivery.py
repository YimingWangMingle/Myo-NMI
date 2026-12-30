"""Read-only regressions against the actual, private A0-R delivery."""
import unittest
from verification import *
class Delivery(unittest.TestCase):
    def test_manifest(self):
        validate()
        manifest=read('videos/manifest.json')
        self.assertEqual(sum(x['frames'] for x in manifest['clips']),5090)
        for f in manifest['clips']:
            self.assertEqual(f['decoded'],f['frames'])
            self.assertEqual(f['sha256'],sha('videos/'+f['filename']))
            self.assertEqual(f['codec'],'h264')
            self.assertEqual(f['fps'],30)
            for w in f['windows']:
                for p in w['sources']:
                    src=manifest['sources'][p]
                    self.assertEqual(src['archive'],read(next(Path('trajectories/closed').glob('*/closed-??-'+p+'.json')))['archive'])
    def test_gates(self):
        gates=read('gate.json')
        for k in ['G1','G2','G3','G4','G5','G6']:
            row=gates['gates'][k]
            self.assertEqual(row['status'],'PASS')
            for p in row['evidence']:self.assertTrue(Path(p).exists(),p)
        self.assertEqual(gates['training_steps'],0)
    def test_all_eight(self):
        results=receipts('closed')
        self.assertEqual(len(results),192)
        m={}
        for r,_,j in results.values():
            m[r['index'],r['cid']]=r
            self.assertIn(r['reason'],['horizon','fall'])
            self.assertEqual(r['strict'],not gate(r))
            self.assertFalse(r['hard_force'])
            self.assertTrue(r['finite'] and r['in_bounds'])
        for i in range(24):
            self.assertEqual(len({m[i,c]['host'] for c in range(1,9)}),1)
            self.assertEqual(m[i,1]['fields'],m[i,2]['fields'])
            self.assertEqual(m[i,1]['model'],m[i,2]['model'])
            self.assertEqual(m[i,1]['strict'],read(T/'previous.json')['records'][i]['strict'])
    def test_thresholds(self):
        limits=P['gates']['G5']
        for r in grid('cycles'):
            t=max(1,10*float(r['noise_N']))
            self.assertEqual(float(r['threshold_N']),t)
            self.assertEqual(r['passed']=='True',min(float(r['increase_N']),float(r['decrease_N']))>=t)
        for r in read(E/'dynamic.json'):
            self.assertGreaterEqual(r['n'],limits['cycles_min']);self.assertGreaterEqual(r['passed']/r['n'],limits['fraction_min'])
    def test_release(self):
        for r in grid('step')+grid('static'):
            self.assertTrue(r['stable']=='True' and 1<=float(r['seconds'])<=5)
            if r['release_check']=='True':
                self.assertLessEqual(abs(float(r['F_N'])-float(r['baseline_N'])),max(.5,.02*float(r['baseline_N'])))
        for r in grid('passive_balance'):
            self.assertLess(float(r['max_exact_error_J']),1e-7)
            if r['v']=='14':self.assertEqual(int(r['count_apparent_gain']),0)
    def test_pairs(self):
        r=read(E/'closed.json')
        by={(x['cid'],x['index']):x for x,_,_ in receipts('closed').values()}
        for a in r['pairs']:
            eligible=[]
            for i in range(24):
                x,y=by[a['left'],i],by[a['right'],i]
                if x['strict'] and y['strict'] and abs(x['speed_m_s']-y['speed_m_s'])<=.03:
                    eligible.append(y['activation_integral']/y['forward_m']-x['activation_integral']/x['forward_m'])
            self.assertEqual(a['matched'],len(eligible))
            if eligible:self.assertAlmostEqual(a['burden_BminusA'],float(np.mean(eligible)))
            else:self.assertEqual(a['burden_BminusA'],'NA')
    def test_stop(self):
        for f in [Path('state.json'),Path('STOPPED_AFTER_A0R')]+[orig(h)/'logs/STOPPED_AFTER_A0R' for h in 'AB']:
            p=read(f)
            self.assertEqual(p['status'],'STOPPED_AFTER_A0R')
            self.assertFalse(p['auto_next']);self.assertEqual(p['train_steps'],0)
        self.assertEqual(subprocess.run(['./run','--resume','--stop-after','A0-R'],capture_output=True).returncode,3)
if __name__=='__main__':unittest.main(verbosity=2)
