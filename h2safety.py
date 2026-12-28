"""Post-selection audit of completed calibration records flagged by the original hard rule."""
from h2core import *

def describe(p):
    with np.load(p) as z:
        g=z['interval'][:,1:3]
        breaches=np.flatnonzero(g.max(axis=1)>50)
        peak,side=np.unravel_index(np.argmax(g),g.shape)
        return dict(first_s=int(breaches[0])/50 if len(breaches) else None,
                    peak_s=int(peak)/50,peak_mm=float(g.max()),side='RL'[side],
                    profile_mm=g[:100].max(axis=1).tolist(),initial_torque=z['motor'][0].tolist())
def inspect_calibration():
    choice=get(R/'choice.json')
    rec=get(R/'records-B.json')
    assert choice['calibration_sha']==hashobj(sorted(rec,key=lambda x:x['id']))
    out=[]
    for v in rec:
        if not v['severe']:continue
        path=R/'runs'/v['id']/'trace.npz'
        assert v['split']=='train' and v['trace_sha']==sha(path)
        info=describe(path)
        assert info['peak_mm']==v['gap']
        out.append(dict(id=v['id'],source=v['source'],index=v['index'],completed=v['completed'],
                        hinge=v['hinge'],hard=v['hard'],cap=v['cap'],ctl=v['ctl'],**info))
    put(R/'screened.json',out)
    print('severe calibration records',len(out))
def compare_passive():
    rec=get(R/'screened.json')
    study=[]
    for idx in sorted({v['index'] for v in rec}):
        part=[v for v in rec if v['index']==idx]
        path=R/'pre_traces'/('period-train-%02d-Normal-Passive'%idx)
        assert (path/'ok').read_text()==sha(path/'trace.npz')
        pv=describe(path/'trace.npz')
        study.append(dict(index=idx,n=len(part),passive=pv,active=part[0],same_2s=all(
              x['profile_mm']==part[0]['profile_mm'] for x in part),
              all_full_gap=all(v['completed'] and v['first_s'] is not None and v['hard'] and not v['hinge'] for v in part)))
    return study
if __name__=='__main__':inspect_calibration()
