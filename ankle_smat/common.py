"""Standalone ankle runner. Only explicitly named private inputs are accessible."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
import sys,json,csv,time,hashlib,shutil,tempfile,fcntl,contextlib
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get('ANKLE_RUN',HERE.parents[1])).resolve()
IN=ROOT/'inputs'
A0=ROOT/'A0'
A=IN/'private/AnkleIntro'
SEED=IN/'private/H2/Results/A/seed'
P=json.loads((HERE/'protocol.yaml').read_text())
SIDES=('R','L')
DT=1/1200
HZ=50

def read(p):return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def arr(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def jsonstr(obj):return json.dumps(obj,default=lambda x:x.item() if np.ndim(x)==0 else x.tolist(),ensure_ascii=False,sort_keys=True,allow_nan=False,indent=2)+'\n'
@contextlib.contextmanager
def lock(p):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield
@contextlib.contextmanager
def atomic(p):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix='.'+p.name,suffix='.part',dir=p.parent)
    try:
        with os.fdopen(fd,'wb') as f:
            yield f
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp,p)
    finally:Path(tmp).unlink(missing_ok=True)
def put(p,obj):
    with atomic(p) as f:f.write((obj if isinstance(obj,str) else jsonstr(obj)).encode())
def table(p,rows):
    import io
    out=io.StringIO()
    fields=dict.fromkeys(k for row in rows for k in row)
    w=csv.DictWriter(out,fieldnames=list(fields))
    w.writeheader();w.writerows(rows)
    put(p,out.getvalue())
def compressed(p,**a):
    with atomic(p) as f:np.savez_compressed(f,**a)
def copy_local(project):
    """Package only simulator, training and development inputs; never open any test bank."""
    project=Path(project).resolve()
    intro=project/'private/AnkleIntro'
    kit,=project.glob('*MyoSuite*v1.1*版')
    h=project/'private/H2/Results/A'
    best=project/'private/H1/Results/A/results/selected'
    files=[intro/x for x in ['ankle.py','demo.py','test_bridge.py','requirements.txt']]
    files.extend(p for p in (intro/'vendor/SMAT-Exo').rglob('*') if p.is_file() and p.suffix in ('','.stl','.xml','.json'))
    files.extend(kit/n for n in ['exosuit.py','exosuit.json','metrics.py','verify.py','README.md','接入调试.md','参数范围.csv'])
    files.extend(h/'seed'/n for n in ['train.npz','wide.npz','challenge.npz','physics.json','h1_selected.npz'])
    files.append(h/'results/identity.json')
    files.extend(best/n for n in ['human.pt','human.sha.json','human.npz','config.json'])
    files.extend((intro/'results').glob('*/*.csv'))
    files.extend((intro/'results').glob('*/*.json'))
    assert sha(best/'human.pt')==read(best/'human.sha.json')['digest']
    assert sha(best/'human.npz')==sha(h/'seed/h1_selected.npz')
    for f in files:
        dest=IN/f.relative_to(project)
        if not dest.exists():
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(f,dest)
        assert sha(dest)==sha(f),f.name
    dest=A0/'checkpoints'
    dest.mkdir(exist_ok=True,parents=True)
    for k in ['human.pt','human.npz','human.sha.json','config.json']:
        shutil.copyfile(best/k,dest/k)
    put(A0/'configs/inputs.json',{str(p.relative_to(IN)):sha(p) for p in sorted(IN.rglob('*')) if p.is_file()})

def host():
    sys.path.insert(0,str(A))
    import demo,ankle
    if Path(demo.__file__).resolve().parent != A or Path(ankle.__file__).resolve().parent!=A:raise RuntimeError('wrong host')
    return demo,ankle

def bank(name):
    if name not in ('train','wide','challenge'):raise ValueError('formal starts are sealed')
    path=SEED/(name+'.npz')
    if sha(path)!=read(SEED.parent/'results/identity.json')['assets'][path.name]:raise ValueError('input changed')
    with np.load(path,allow_pickle=False) as z:
        if set(z['split'])!={name}:raise ValueError(name)
        return {k:z[k] for k in ('state','obs','source','phase','fraction','tick')}
def verify_inputs():
    import mujoco as mj
    h,an=host()
    assert mj.__version__==P['environment']['mujoco'] and np.__version__==P['environment']['numpy']
    b,w=h.inputs()
    subjects=set();starts=set();strides=set();out={}
    for name,lo,hi in [('train',100,3000),('wide',3100,3550),('challenge',3100,3550)]:
        z=bank(name);n=P['split'][name]
        assert min(z['source'])>=lo and max(z['source'])<hi
        groups=set(z['source']); states={arr(x) for x in z['state']}
        with np.load(SEED/(name+'.npz'),allow_pickle=False) as f:segments={arr(x) for x in f['stride_states']}
        assert len(groups)==len(states)==n
        assert not (subjects & groups or starts & states or strides & segments)
        subjects.update(groups);starts.update(states);strides.update(segments)
        bins=(z['fraction']*6).astype(int)
        assert np.bincount(bins).tolist()==[n//6]*6
        out[name]=dict(count=n,bins=np.bincount(bins),source_frame_bounds=[int(min(groups)),int(max(groups))],
                       stride_states=len(segments),short=[int(np.flatnonzero(bins==i)[0]) for i in range(6)])
    out.update(archive_holdout='C2 A-only sealed 30 per historical reports; verify lock metadata on A without loading states',
               reference_records=1,original_human_action=arr(h.actor(w,h.IDENTITY['human_in'])),
               versions=[sys.version.split()[0],np.__version__,mj.__version__],input_fingerprints=sha(A0/'configs/inputs.json'))
    put(A0/'configs/splits.json',out)
    return out
def preflight():
    if not __debug__:raise ValueError('assertions required')
    for name,expected in read(A0/'configs/inputs.json').items():
        if sha(IN/name)!=expected:raise ValueError('input drift '+name)
    if (ROOT/'STOP').exists():raise InterruptedError('STOP')
    if shutil.disk_usage(ROOT).free < P['resources']['minimum_free_GiB']*2**30:raise OSError('disk reserve')
if __name__=='__main__':
    if len(sys.argv)>1:copy_local(sys.argv[1])
    preflight();print(jsonstr(verify_inputs()))
