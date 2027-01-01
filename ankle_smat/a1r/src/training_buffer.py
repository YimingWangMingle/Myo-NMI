"""Normalize only the array storage of actor tensors copied across process boundaries."""
from host_gate import require_worker
require_worker()
from basis import *
from load_response import _original_sweep
def align(w):
    out=[]
    for original in w:
        x=np.asarray(original)
        assert x.dtype==np.float32
        mem=np.empty(x.nbytes+64,np.uint8)
        idx=(-mem.ctypes.data)%64
        z=mem[idx:idx+x.nbytes].view(x.dtype).reshape(x.shape)
        z[:]=x
        assert z.ctypes.data%64==0 and z.tobytes()==x.tobytes()
        z.setflags(write=False)
        out.append(z)
    return tuple(out)
def serialize_sweep(job):
    i,n,w,record=job
    return _original_sweep((i,n,align(w),record))
def witness(w):
    from packet_audit import equivalence
    return equivalence((10,align(w)))
def compare():
    from packet_audit import equivalence,concurrent,multiprocessing,init_worker
    w=weights(T/'latest.npz')
    a=equivalence((1,w))
    with concurrent.futures.ProcessPoolExecutor(2,mp_context=multiprocessing.get_context('fork'),initializer=init_worker) as ex:
        results=list(ex.map(witness,[w]*2))
    rows=[a]+results
    print(H,'loaded',a['wave'][:12],'aligned',[r['wave'][:12] for r in results],[(r['exact'],r['first']) for r in results])
    put(Path('logs',f'buffer-{H}.json'),rows)
    assert all(a['wave']==r['wave'] and r['exact'] and r['max_initial_action_drift']==0. for r in rows)
if __name__=='__main__':compare()
