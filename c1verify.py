"""Before evaluation, verify restored network/optimizer and paired development signals."""
import sys
import numpy as np
from pathlib import Path
import json

def get(p):return json.loads(p.read_text())
from c1signal import ALL,BASE,STAGE


def weights():
    import torch
    from c1prepare import S
    from p0r_auto import sha
    from walker import actor
    read=get(S/'decision.json')
    d=torch.load(S/'revised.pt',map_location='cpu',weights_only=True)
    assert d['step']==read['step']==BASE+read['stage']*STAGE
    assert d['mode']=='context' and d['c1']['scale']==.05 and d['c1']['human_sha']==sha(S/'human.npz')
    for k,i in zip(d['actor'].values(),actor(S/'revised.npz')):
        np.testing.assert_array_equal(k.numpy(),i)
    for key in ('pi_opt','vf_opt'):
        assert d[key]['state'] and d[key]['param_groups']
        for v in d[key]['state'].values():
            assert all(torch.isfinite(q).all() for q in v.values())
    print('verified checkpoint and optimizer states',d['step'],flush=True)

def alignment(root):
    from c1score import pairs
    dev=get(root/'A/seed/decision.json')
    path=root/dev['host']/'results/train'/f"dev{dev['step']:08d}"
    rows=[get(p) for p in sorted(path.glob('revised-*/metrics.json'))]
    refs=get(root/'A/results/controls/summary.json')+get(root/'B/results/references/summary.json')+get(root/'A/results/calibration/summary.json')
    assert len(rows)==6 and len(refs)==36
    for mode in ['fixed','swapped','normal','oldctx','fatnom','fatpass']:
        group=[r for r in refs if r['mode']==mode]
        assert len(group)==6
        result=pairs(rows,group)
        if mode in ('fixed','swapped','normal'):
            for r,b in zip(rows,group):
                assert r['policy']==b['policy']==dev['npz']
                assert abs(min(r['seconds'],20.)-min(b['seconds'],20.))<1e-6
                if r['first5'] is not None:assert abs(r['first5']-b['first5'])<1e-10
        print(mode,sum(x['passed'] for x in group),result['valid'],result['mean_pct'])
if __name__=='__main__':
    if sys.argv[1]=='weights':weights()
    else:
        alignment(Path(sys.argv[1]))

