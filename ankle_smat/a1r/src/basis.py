"""A1-R standalone loader. No controller or nonzero requests."""
from host_gate import require_worker
require_worker()
import os,sys,time,math,shutil,subprocess,json,hashlib,functools
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','LP_NUM_THREADS'):os.environ[k]='1'
ROOT=Path(__file__).resolve().parents[1];os.chdir(ROOT)
os.environ['ANKLE_RUN']=str(ROOT)
sys.path.insert(0,str(ROOT/'runtime/eval'))
from common import read,put,table,compressed,atomic,lock,sha,arr,DT,HZ,jsonstr,P as LOCKED
from trials import Phase,events,rolling,gate,foot_ids,vertical
from gait import compare,target,LABELS,condition,from_sim
from resources import capacity,pressure,lease
import numpy as np
import mujoco as mj
P=read('protocol.yaml');L=read('inputs.lock.json');H=require_worker()
T=ROOT/'inputs/policy';SIDE='RL';C={int(i):v for i,v in P['conditions'].items()}
assert __debug__ and L['protocol']==sha('protocol.yaml') and L['git']==P['base']
assert P['scope']==P['stop_after']=='A1-R' and P['device']=='v1.4' and P['command_N']==[0,0] and P['trainable']==['human_actor','human_critic']
assert C=={2:'bare',3:'mass',5:'passive'} and LOCKED['version']=='ankle-1.1' and LOCKED['gates']['strict']==P['gate']
assert mj.__version__==LOCKED['environment']['mujoco'] and np.__version__==LOCKED['environment']['numpy'] and sys.version_info[:2]==(3,12)
assert np.array_equal(target()['tol'],P['tol']) and P['inherited']==4063232 and P['strict_min']==22
def allow(stage,trainable='human',mode='bare'):
    if stage not in P['stages'] or trainable!='human' or mode not in C.values():raise ValueError('outside A1-R')
    if (ROOT/'STOP').exists() or (ROOT/'STOPPED_AFTER_A1R').exists():raise InterruptedError('stopped')
def valid():
    for key,h in L['files'].items():assert sha(key)==h,key
    assert sha('logs/protocol.md')==L['spec'] and sha('ops/lease.json')==sha('inputs/lease.json')
    assert sha(T/'latest.npz')==L['policy']==read(T/'previous.json')['gate']['weights']
    assert sha(T/'latest.pt')==read(T/'latest.sha.json')['digest']
    assert read(T/'latest.sha.json')['steps']==P['source_steps']+P['inherited']
    return sha('inputs.lock.json')
@functools.lru_cache(None)
def bank(name):
    if name not in ('train','dev'):raise ValueError('sealed')
    p='inputs/train.npz' if name=='train' else 'reference/starts/dev.npz'
    assert L['files'][p]==sha(p)
    with np.load(p,allow_pickle=False) as z:
        assert set(z['split'])=={name} and len(z['state'])==P[name]
        b={k:z[k] for k in ('state','obs','source','fraction')}
    if name=='dev':assert [arr(x) for x in b['state']]==read('inputs/start-lock.json')['starts']
    for a in b.values():a.setflags(write=False)
    return b
def weights(path):
    with np.load(path,allow_pickle=False) as z:w=tuple(z['p%d'%i] for i in range(6))
    assert [x.shape for x in w]==[(256,67),(256,),(128,256),(128,),(26,128),(26,)]
    for x in w:assert np.isfinite(x).all();x.setflags(write=False)
    return w
@functools.lru_cache(None)
def load(v='14'):
    if v!='14':raise ValueError('v1.4 only')
    rt=ROOT/'runtime/14'
    sys.path.insert(0,str(rt/'private/AnkleIntro'))
    import ankle,demo
    ex=ankle.exosuit
    for mod in (ex,ankle.metrics):assert Path(mod.__file__).parent==rt/'kit' and sha(mod.__file__)==L['full_v14'][Path(mod.__file__).name]
    assert demo.exosuit is ex and Path(demo.__file__).parent==rt/'private/AnkleIntro'
    ankle.XML=ROOT/'inputs/field/26muscle_3D/myoLeg26_BASELINE.xml'
    return ankle,demo,ex
def make(mode,name):
    if mode not in C.values():raise ValueError('no active interface')
    an,demo,ex=load()
    e=demo.Trial(mode,bank(name),ex.read_config())
    assert e.m.hfield_size[0].tolist()==[100,30,1,30] and e.m.geom('terrain').pos[0]==90
    assert e.m.opt.integrator==mj.mjtIntegrator.mjINT_EULER and e.nsub==24 and e.m.opt.timestep==DT
    assert (e.suit is not None)==(mode=='passive') and np.all(e.m.actuator_dyntype==mj.mjtDyn.mjDYN_MUSCLE)
    return e
def obs(e):
    o=e.observe();o[64]=P['speed']
    assert len(o)==67 and o[64]==np.float32(.9)
    return o
def zero(r,cmd):
    assert cmd[0]==cmd[1]==0.
    if r:
        for s in SIDE:
            a=r[s];assert abs(a['active_N'])<=1e-8 and abs(a['passive_N']-a['total_N'])<=1e-7
def force_step(e,v,cmd):
    m,d=e.m,e.d;s=e.suit
    assert v=='14' and cmd[0]==cmd[1]==0.
    d.qfrc_applied[:]=e.other_forces
    if not s:mj.mj_step(m,d);return None
    ex=load()[2]
    mj.mj_step1(m,d)
    before=d.qpos.copy()
    q,records,new=ex.generalized_forces(m,d,s.mounts,cmd,stroke_mm=s.stroke,dt_s=DT)
    for t in s.mounts:
        r=records[t.side];r['hinge']=d.xanchor[t.ankle].copy();r['axis']=d.xaxis[t.ankle].copy()
    d.qfrc_applied[:]+=q
    mj.mj_step2(m,d)
    s.stroke=ex.finish_interval(m,d,s.mounts,records,before,DT)
    zero(records,cmd)
    return records
def timing_model(e):
    m=e.m
    return dict(xml=sha('inputs/field/26muscle_3D/myoLeg26_BASELINE.xml'),mass=arr(m.body_mass),inertia=arr(m.body_inertia),
       names=[m.actuator(i).name for i in range(m.nu)],contacts=[m.geom(x).id for x in ('ground-plane','terrain')],
       dt=m.opt.timestep,nsub=e.nsub,total_mass=float(m.body_mass.sum()),joints=[list(map(int,x)) for x in (e.pi,e.vi,e.si)],
       sensor_names=[m.sensor(i).name for i in range(m.nsensor)],terrain=sha('inputs/field/terrain_config.xml'))
