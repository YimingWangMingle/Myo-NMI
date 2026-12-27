"""Read-only signal audit on the same archived states. No trajectory replay."""
from pathlib import Path
import sys,json
import numpy as np
from c1score import read,digest

def weights(f):
    with np.load(f) as z:return [z[f'p{i}'].astype('float64') for i in range(6)]
def action(w,q):
    for a,b in zip(w[::2],w[1::2]):q=np.tanh(q@a.T+b)
    return 4*q
def audit(base):
    lock=read(base/'A/results/c1.lock')
    for h in 'AB':
        assert digest(base/h/'results/c1.lock')==read(base/h/'results/verified.json')['lock']
    policies={m:base/'A/seed'/(name+'.npz') for m,name in [('oldctx','old-context'),('revised','revised')]}
    assert all(digest(p)==lock['policies'][m] for m,p in policies.items())
    w={m:weights(p) for m,p in policies.items()}
    parts={m:[] for m in policies}
    n=0
    for h in 'AB':
        for i in lock['split'][h]:
            folder=base/h/f'results/final/revised-{i:02d}'
            d=read(folder/'metrics.json')
            with np.load(folder/'trace.npz',allow_pickle=False) as z:
                actual=z['capacity'];q=z['exo_in'].astype('float64');u=4*z['raw']
            mask=np.any(actual!=1.,axis=1)
            assert int(mask.sum())==d.get('changed_n',0)
            if not mask.any():continue
            n+=1
            q=q[mask]
            expected=action(w['revised'],q)
            np.testing.assert_allclose(u[mask],expected,atol=3.e-6,rtol=0.)
            neutral=q.copy();neutral[:,4:]=0
            for m,scale in [('oldctx',.3),('revised',.05)]:
                x=neutral.copy();x[:,4:]=(actual[mask]-1.)/scale
                cur=action(w[m],x)
                parts[m].append(np.stack((cur,cur-action(w[m],neutral)),axis=-1))
    result=dict(episodes=n,changed_steps=0)
    for m,arrays in parts.items():
        if arrays:
            group=np.concatenate(arrays,axis=0)
            raw,diff=np.sqrt((group**2).mean(axis=(0,1)))
            result[m]=dict(request_rms_Nm=float(raw),change_rms_Nm=float(diff),ratio_pct=float(100*diff/raw))
            result['changed_steps']=len(group)
    return result
if __name__=='__main__':
    output=audit(Path(sys.argv[1]))
    Path(sys.argv[2]).write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')
    print(output)
