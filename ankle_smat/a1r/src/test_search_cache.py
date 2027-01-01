"""Verify receipt validation, interrupted transfer and exact restart for future training traces."""
from host_gate import require_worker
require_worker()
import tempfile,unittest
from unittest.mock import patch
import search_cache as cache
from basis import read,put,sha,Path,ROOT,H

class Transfer(unittest.TestCase):
    def test_names(self):
        for key in ['search/start-00.json','search/plus-050.npz','search/fit-078.json','search/probe.ready']:
            self.assertTrue(cache.traced(key))
        for key in ['search/summary.json','search/initial.npz','search/heldout/04.npz','search/../latest.pt','full/2-12.npz']:
            self.assertFalse(cache.traced(key))
        m=dict(scope='A1-R',host='A',candidate='cycle-A-00123',files={'search/plus-000.json':'1'},transfer='t')
        v=dict(m,verified=['Mac','B'],backing='cold/search/cycle-A-00123/t')
        self.assertTrue(cache.accepted(v,m))
        for extra in [dict(verified=['Mac']),dict(files={}),dict(host='B'),dict(backing='/tmp'),dict(candidate='other')]:
            self.assertFalse(cache.accepted(dict(v,**extra),m))
    def test_retain(self):
        if H!='A':
            self.assertEqual(cache.staged(lambda *a: 'B',Path('work/a'),None,{}),'B')
            return
        with tempfile.TemporaryDirectory(dir=ROOT/'work') as temp:
            d=Path(temp);f=d/'candidates/cycle-A-00000';f.mkdir(parents=True)
            ref=d/'input';ref.write_bytes(b'replay')
            c=dict(mode='bare',split='train',trainable='human')
            def train(folder,path,cfg):
                target=folder/'search';target.mkdir(exist_ok=True,parents=True)
                if (target/'summary.json').is_file():return read(target/'summary.json')
                self.assertEqual(folder.parent.parent.parent,Path('/dev/shm'))
                (target/'initial.npz').write_bytes(ref.read_bytes())
                put(target/'plus-000.json',dict(score=0))
                meta=dict(proposal=sha(ref))
                put(target/'summary.json',meta)
                return meta
            with patch.object(cache,'OUT',d),patch.object(cache,'hand_over',return_value=set()) as transfer:
                a=cache.staged(train,f,ref,c)
                b=cache.staged(train,f,ref,c)
                self.assertEqual(a,b);transfer.assert_called_once()
                self.assertEqual(sha(f/'search/initial.npz'),sha(ref))
                self.assertEqual(read(f/'search/plus-000.json'),dict(score=0))
                self.assertTrue(read(f/'pending-search.json')['done'])
                self.assertFalse(Path(read(f/'pending-search.json')['tmp']).exists())
if __name__=='__main__':unittest.main()
