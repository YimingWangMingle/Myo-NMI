"""Read-only audit of both H1 machines' control-time samples after acceptance."""
import argparse, hashlib, json, os
from pathlib import Path
import numpy as np
from h1bridge import digest, read, put, agreement

FIELDS=('time','pose','feet','state','human_in','human_out','steps','cmd','interval','ctrl','loads','act','force')
def hash_array(a):
    a=np.ascontiguousarray(a)
    assert np.isfinite(a).all()
    h=hashlib.sha256(str((a.dtype.str,a.shape)).encode())
    h.update(a.tobytes())
    return h.hexdigest()
def evidence(folder):
    record=read(folder/'confirmed.json')
    c,v=record['candidate'],record['verdict']
    assert agreement(c,v) and digest(folder/'human.npz')==c['sha']
    rows=read(folder/'summary.json')
    assert sorted(t['index'] for t in rows)==list(range(24))
    results=[]
    for row in sorted(rows,key=lambda t:t['index']):
        p=folder/('passive-%02d'%row['index'])/'trace.npz'
        assert digest(p)==row['trace_sha'] and row['human']==c['sha']
        assert row['checked_torque_substeps']==row['steps'] and row['peak_actual_torque']==0
        assert row['finite'] and row['resets']==1
        with np.load(p,allow_pickle=False) as z:
            steps=z['steps'].astype(np.int64)
            assert steps.sum()==row['steps'] and (steps>0).all()
            assert len(steps)+1==len(z['state'])==len(z['time'])
            assert not z['cmd'].any() and not z['interval'][:,3:5].any()
            if row['completed']:assert len(steps)==4500 and steps.sum()==108000
            h={}
            for name in FIELDS:
                a=z[name]
                if name in ('act','force'):
                    if len(a)==steps.sum():a=a[np.cumsum(steps)-1]
                    assert len(a)==len(steps)
                h[name]=hash_array(a)
            results.append(dict(index=row['index'],start=row['start_sha'],controls=len(steps),
                physical=row['steps'],passed=row['passed'],fall=row['fall'],signals=h))
    return dict(policy=c['sha'],inputs=c['inputs'],samples=results)
def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('output',type=Path)
    a.add_argument('--selected',type=Path)
    a.add_argument('--peer-sha256',help='Digest printed for the independent machine')
    args=a.parse_args()
    x=evidence(args.selected or Path(os.environ['RUN'])/'selected')
    put(args.output,x)
    if args.peer_sha256:
        stamp=dict(local=digest(args.output),peer=args.peer_sha256,policy=x['policy'],
            fields=len(FIELDS),controls=sum(q['controls'] for q in x['samples']),
            substeps=sum(q['physical'] for q in x['samples']),starts=len(x['samples']))
        put(Path(os.environ['RUN'])/'control_comparison.json',stamp)
        if stamp['local']!=stamp['peer']:raise ValueError('Different control data: inspect the per-field hashes')
    print('starts',len(x['samples']),'controls',sum(q['controls'] for q in x['samples']),
          'physical',sum(q['physical'] for q in x['samples']),'digest',digest(args.output))
if __name__=='__main__':main()
