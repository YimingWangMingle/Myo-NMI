"""Compare loaded weights, worker serialization and old/new waveform calculations on a training case."""
from host_gate import require_worker
require_worker()
from toe_release import *
def equivalence(job):
    j,w=job;e=sim()
    p=weights(T/'latest.npz')
    assert all(np.array_equal(i,k) for i,k in zip(w,p,strict=True))
    def probe(weights):
        a=dict(shapes=[(v.strides,int(v.ctypes.data%64),v.flags.c_contiguous,v.flags.writeable) for v in weights])
        i=0;restore(e,i)
        a['ob']=arr(obs(e));a['act']=arr(load()[1].actor(weights,obs(e)))
        r,t=_original_sweep((i,270,weights,True))
        a['path']=arr(t['action']);a['q']=arr(np.asarray(t['qpos']));a['early']=t['action'][:32].copy()
        return a
    loaded=probe(p)
    sent=probe(w)
    r1,base=wf.packet((0,270,w));r2,observed=packet_release((0,270,w))
    r3,repeat=wf.packet((0,270,w));r2.pop('release')
    assert jsonstr(r1)==jsonstr(r2)==jsonstr(r3)
    np.testing.assert_array_equal(base,observed);np.testing.assert_array_equal(base,repeat)
    change=np.where((loaded['early']!=sent['early']).any(1))[0]
    return dict(job=j,old_vs_new=True,wave=arr(base),exact=loaded['q']==sent['q'],first=int(change[0]) if len(change) else None,
         max_initial_action_drift=np.max(np.abs(loaded['early'][0]-sent['early'][0])),loaded={k:v for k,v in loaded.items() if k!='early'},sent={k:v for k,v in sent.items() if k!='early'})
from load_response import _original_sweep
def main():
    w=weights(T/'latest.npz')
    tests=[equivalence((0,w))]
    with concurrent.futures.ProcessPoolExecutor(2,mp_context=multiprocessing.get_context('fork'),initializer=init_worker) as pool:
        tests.extend(pool.map(equivalence,[(j,w) for j in range(1,4)]))
    for a in tests:print(H,a['job'],a['wave'][:10],a['exact'],a['first'],a['max_initial_action_drift'],[r[1] for r in a['loaded']['shapes']],[r[1] for r in a['sent']['shapes']])
    put(LOG/f'packet-equivalence-{H}.json',tests)
if __name__=='__main__':main()
