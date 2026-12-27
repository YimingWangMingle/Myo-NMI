"""C2 shared runtime and full walker snapshots."""
import os, json, time, copy, hashlib, random, sys
from pathlib import Path
import numpy as np
import p0
from p0r_auto import get, sha, dump, iso, fingerprint
from p0r_conf import starts, summarize
from walker import mj, Walker, actor, forward, KIT, STATE
R=p0.RUN
S=R.parent/'seed'
SRC=Path(__file__).resolve().parent
N=int(os.environ['C2_N'])
H=p0.HOST
C=get(SRC/'C2.json')
def budget(reserve=0,train=False):
    if (R/'STOP').exists() or time.time()+reserve>=C['stop_epoch']-(1320 if train else 0):
        raise TimeoutError('C2 stop or time reserve reached')
def lock(path,data):
    if path.exists():assert get(path)==data,path
    else:dump(path,data)
def arrsha(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def readbank(file):
    with np.load(file,allow_pickle=False) as z:return {k:z[k] for k in z.files if k!='stride_states'}
def path(n):return R/'starts'/(n+'.npz')
def init(w,h,z,i):
    w.target=1.25;w.reset_count=0
    w.reset(state=z['state'][i],history=z['history'][i])
    w.human=h;w.path_width=h[0].shape[1]
    assert w.obs()[64]==1.25 and w.reset_count==1
def snapshot(w,rng):
    meta=['t0','x0','line_y','path_prev','path_vy','path_width','target','k','reset_count','elapsed','fall','n','reason']
    return dict(state=w.save().copy(),attrs={key:copy.deepcopy(getattr(w,key)) for key in meta+['course'] if hasattr(w,key)},
      rho=np.asarray(w.scale.ratios())[:,0],hist=w.hist.copy(),out=w.out.copy(),
      observation=w.obs().copy(),sensor=w.d.sensordata.copy(),time=float(w.d.time),act=w.d.act.copy(),
      rng=copy.deepcopy(rng.bit_generator.state),python=random.getstate(),numpy=np.random.get_state())
def restore(w,sp,rng):
    w.scale.set(sp['rho'])
    mj.mj_resetData(w.m,w.d)
    mj.mj_setState(w.m,w.d,sp['state'],STATE)
    mj.mj_forward(w.m,w.d)
    for key,v in sp['attrs'].items():setattr(w,key,copy.deepcopy(v))
    w.hist[:]=sp['hist'];w.out[:]=sp['out']
    rng.bit_generator.state=copy.deepcopy(sp['rng'])
    random.setstate(sp['python']);np.random.set_state(sp['numpy'])
    np.testing.assert_array_equal(w.obs(),sp['observation'])
    np.testing.assert_array_equal(w.d.sensordata,sp['sensor'])
    np.testing.assert_array_equal(w.d.act,sp['act'])
    assert w.d.time==sp['time']
def inputs():
    budget()
    expected=get(S/'c1.lock')
    for f,h in C['seed_files'].items():assert sha(S/f)==h,f
    assert sha(S/'human.npz')==expected['human'] and sha(S/'context.npz')==expected['policies']['revised']
    assert sha(S/'c1.lock')==sha(Path(os.environ['PREVIOUS_C1'])/'results/c1.lock')
    assert sha(S/'generator.npz')==sha(p0.D/'models/human.npz')
    assert sha(S/'c1test.json') and get(S/'c1test.json')['digest']==expected['bank']
    w=Walker()
    assert w.m.na==26 and w.m.nu==28 and abs(w.m.opt.timestep-1/1200)<1e-12
    data=dict(base=C['base'],protocol=sha(SRC/'C2_PROTOCOL.md'),config=sha(SRC/'C2.json'),
      version=mj.__version__,engine=sha(SRC/'interval.cc'),norm=.05,
      models={str(q.relative_to(KIT)):sha(q) for q in sorted((KIT/'smat_inputs/models').rglob('*.xml'))},
      interface={n:sha(KIT/'tools'/(n+'.py')) for n in ['human','hippo_probe','starts','pilot']},
      starts={n:sha(starts(n)) for n in ['train','dev','heldout','wide','blind']},
      state=w.nstate,ref=sha(KIT/'reference_subset.npz'),ref_length=w.length,dt=w.m.opt.timestep,
      body=arrsha(w.m.body_mass),gain=arrsha(w.m.actuator_gainprm),joints=arrsha(w.m.jnt_range))
    lock(R/'inputs.json',data)
    print('inputs',fingerprint(data),flush=True)
