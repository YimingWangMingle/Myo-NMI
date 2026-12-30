"""Restricted A0-R input loader. One vendor version per Python process."""
import os,sys,json,hashlib,time,platform,subprocess
from pathlib import Path
for var in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS','LP_NUM_THREADS'):os.environ[var]='1'
ROOT=Path(__file__).resolve().parents[1];os.chdir(ROOT)
os.environ['ANKLE_RUN']=str(ROOT)
sys.path.insert(0,str(ROOT/'runtime/eval'))
from trials import Phase,events,rolling,gate,foot_ids,vertical
from gait import compare,target,LABELS
from common import DT,HZ,arr,read,sha,atomic,compressed,put,lock,table
import numpy as np
import mujoco as mj
H=os.environ.get('H','Mac')
P=read('protocol.yaml');C=P['conditions'];T=ROOT/'inputs/policy'
SIDE='RL'
assert P['scope']==P['stop_after']=='A0-R' and P['forbid_training'] and P['train_steps']==0 and __debug__
assert read('runtime/eval/protocol.yaml')['version']=='ankle-1.1'
assert sys.version_info[:2]==(3,12) and np.__version__==P['numpy'] and mj.__version__==P['mujoco']
def inputs():
    with np.load('reference/starts/dev.npz',allow_pickle=False) as z:
        assert set(z['split'])=={'dev'}
        b={k:z[k] for k in ('state','obs','source','fraction')}
    assert [arr(x) for x in b['state']]==read('inputs/start-lock.json')['starts']
    assert sha(T/'latest.npz')==read(T/'previous.json')['gate']['weights']
    with np.load(T/'latest.npz',allow_pickle=False) as z:w=tuple(z['p%d'%i] for i in range(6))
    for a in w:a.setflags(write=False)
    return b,w
B,W=inputs()
def load(v):
    assert v in ('11','14')
    rt=ROOT/'runtime'/v
    if 'ankle' not in sys.modules:sys.path.insert(0,str(rt/'private/AnkleIntro'))
    import ankle,demo
    ex=ankle.exosuit
    for mod in (ex,ankle.metrics):assert Path(mod.__file__).parent==rt/'kit'
    assert demo.exosuit is ex and Path(demo.__file__).parent==rt/'private/AnkleIntro'
    ankle.XML=ROOT/'inputs/field/26muscle_3D/myoLeg26_BASELINE.xml'
    return ankle,demo,ex
def env(v,mode='passive',i=0):
    an,demo,ex=load(v)
    e=demo.Trial(mode if mode in ('bare','mass','passive') else 'active',B,ex.read_config())
    e.reset(i)
    assert e.m.hfield_size[0].tolist()==[100,30,1,30] and e.m.geom('terrain').pos[0]==90
    assert e.m.opt.integrator==mj.mjtIntegrator.mjINT_EULER
    return e
def obs(e):
    o=e.observe()
    o[64]=P['speed']
    assert len(o)==67 and o[64]==np.float32(.90)
    return o
def fingerprint(v):
    an,demo,ex=load(v)
    fixed=np.asarray(demo.IDENTITY['human_in'],np.float32)
    a=demo.actor(W,fixed);cfg=read(T/'config.json')
    assert a.shape==(26,) and cfg['input_speed']==.9
    assert sha(T/'latest.pt')==read(T/'latest.sha.json')['digest']
    n=read(T/'latest.sha.json')['steps']
    assert n-P['source_steps']==P['additional_steps']
    return dict(pt=sha(T/'latest.pt'),export=sha(T/'latest.npz'),weights=[arr(x) for x in W],
        fixed_in=arr(fixed),action=arr(a),excitations=arr(.5+.5*np.clip(a,-1,1)),config=sha(T/'config.json'),
        total=n,additional=4063232,norm='identity; four contacts / model weight, tanh(dy), tanh(4vy)',train_steps=0)
def timing_model(e):
    m=e.m
    return dict(xml=sha('inputs/field/26muscle_3D/myoLeg26_BASELINE.xml'),mass=arr(m.body_mass),inertia=arr(m.body_inertia),
      names=[m.actuator(i).name for i in range(m.nu)],contacts=[m.geom(x).id for x in ('ground-plane','terrain')],
      dt=m.opt.timestep,nsub=e.nsub,body_count=m.nbody,total_mass=float(m.body_mass.sum()),joints=[list(map(int,x)) for x in (e.pi,e.vi,e.si)],
      sensor_names=[m.sensor(i).name for i in range(m.nsensor)],terrain=sha('inputs/field/terrain_config.xml'))
def force_step(e,v,cmd):
    m,d=e.m,e.d;s=e.suit
    d.qfrc_applied[:]=e.other_forces
    if not s:mj.mj_step(m,d);return None
    ex=sys.modules['ankle'].exosuit
    mj.mj_step1(m,d)
    before=d.qpos.copy()
    q,records,new=ex.generalized_forces(m,d,s.mounts,cmd,stroke_mm=s.stroke,dt_s=DT)
    for t in s.mounts:
        r=records[t.side]
        r['hinge']=d.xanchor[t.ankle].copy()
        r['axis']=d.xaxis[t.ankle].copy()
    d.qfrc_applied[:]+=q
    mj.mj_step2(m,d)
    s.stroke=ex.finish_interval(m,d,s.mounts,records,before,DT) if v=='14' else new
    return records
def validate():
    a=read('lock.json')
    for f,digest in a['files'].items():assert sha(f)==digest,f
    assert a['protocol']==sha('protocol.yaml')
    return a
def selftest(v,when='pre'):
    an,demo,ex=load(v)
    kit=ROOT/'runtime'/v/'kit'
    mods={n:dict(path=str(kit/n),sha=sha(kit/n)) for n in read('inputs/versions.json')[v]}
    assert all(x['sha']==read('inputs/versions.json')[v][k] for k,x in mods.items())
    fp=fingerprint(v)
    base=env(v,'bare');mass=env(v,'mass')
    assert not base.suit and not mass.suit
    assert not any(base.m.body(i).name.startswith(('ankle_pack','ankle_band','ankle_brace')) for i in range(base.m.nbody))
    assert abs(mass.m.body_mass.sum()-base.m.body_mass.sum()-1.04)<1e-10
    assert np.array_equal(base.m.actuator_actadr,np.arange(26))
    assert np.all(base.m.actuator_dyntype==mj.mjtDyn.mjDYN_MUSCLE)
    e=env(v)
    assert not e.suit.stroke.any() and e.suit.stroke.shape==((2,3) if v=='14' else (2,))
    assert np.array_equal(mass.m.body_mass,e.m.body_mass) and np.array_equal(mass.m.body_inertia,e.m.body_inertia)
    names=timing_model(e)
    tests={}
    if when=='pre':
        p=subprocess.run([sys.executable,'-B','verify.py','-v'],cwd=kit,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        put(ROOT/'logs'/f'{H}-{v}-vendor.log',p.stdout)
        assert p.returncode==0 and 'OK' in p.stdout and 'skipped' not in p.stdout,p.stdout[-450:]
        tests['vendor']=int(p.stdout.split('Ran ')[-1].split()[0])
        if v=='14':
            p=subprocess.run([sys.executable,'-B','demo.py'],cwd=kit,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
            put(ROOT/'logs'/f'{H}-{v}-example.log',p.stdout)
            assert not p.returncode,p.stdout[-500:]
        assert not np.any(base.d.qfrc_applied) and not np.any(mass.d.qfrc_applied)
        cmd=np.array([40.,0.]);e.d.ctrl[:]=.5+.5*demo.actor(W,obs(e))
        for _ in range(24):r=force_step(e,v,cmd)
        assert abs(e.d.time-.02)<1e-10 and np.isfinite(e.d.qpos).all()
        tests.update(q=arr(e.d.qpos),tau=[r[s]['tau_Nm'] for s in SIDE],load=[r[s]['total_N'] for s in SIDE],state=arr(e.suit.stroke))
        e.reset(0);assert not e.suit.stroke.any()
        for bad in (-.01,100.01):
            try:ex.generalized_forces(e.m,e.d,e.suit.mounts,[bad,0.],stroke_mm=e.suit.stroke,dt_s=DT)
            except ValueError:pass
            else:raise AssertionError('accepted invalid command')
    j=dict(role=H,version=v,frozen=fp,python=platform.python_version(),numpy=np.__version__,mujoco=mj.__version__,
       modules=mods,bare=timing_model(base),loaded=names,adapt=tests,host=str(an.__file__),cfg=ex.read_config(),
       mount=[dict(side=t.side,rest=t.rest_mm,A=t.a_local_m,B=t.b_local_m) for t in e.suit.mounts])
    put(ROOT/'logs'/f'{H}-{v}-{when}.json',j)
    print(H,v,when,tests.get('vendor'),fp['action'][:10],flush=True)
def checkpoint_check():
    import torch
    torch.set_num_threads(1)
    assert sha(T/'latest.pt')==read(T/'latest.sha.json')['digest']
    ck=torch.load(T/'latest.pt',map_location='cpu',weights_only=False)
    assert ck['step']==12210176 and ck['base']+ck['added']==ck['step']
    assert all(np.array_equal(t.detach().numpy(),a) for t,a in zip(ck['actor'].values(),W,strict=True))
    assert ck['normalization']=='identity with weight-scaled contacts and tanh(dy), tanh(4vy)'
    put(ROOT/'logs'/f'{H}-checkpoint.json',dict(step=ck['step'],source=P['source_steps'],extra=ck['step']-P['source_steps'],normalization=ck['normalization'],torch=torch.__version__,matched=True))
if __name__=='__main__':
    if sys.argv[1]=='checkpoint':checkpoint_check()
    else:selftest(*sys.argv[1:])
