"""H2 immutable inputs, deterministic controls and physical-step accounting."""
import csv, hashlib, json, os, platform, sys, time, tempfile
from pathlib import Path
import numpy as np
import p0
from walker import Walker, actor, forward, KIT, mj
from c1signal import profile
from p0r_conf import hard

ROOT=Path(os.environ['ROOT'])
SRC=ROOT/'src'
R=ROOT/'results'
S=ROOT/'seed'
H=os.environ['H']
N=int(os.environ['H2_CPU'])
BASE='5d37f88e281369a0db0f72453a7632cedef8d951'
FILES=dict(zip(('h1_selected.npz','nominal.npz','physics.json','train.npz','wide.npz','challenge.npz'),(
'1b3c0cd71482879b62217e6a37d5c1244c57d246f9c9931b2aa91c543f42a765',
'e8848177dd33c80e5bc348c16935c5af18bdfa6ac7e0d0869ef80f2fdf3e89cc',
'ad10e69467509a6f5bcc2c415d8082f957bc5f8f33fe3e0227410c36248b3f28',
'1d44efc78f5854fddc0d08c6268250a700287f838ce6ac3a46a7975a78ee09c5',
'fb713fdef6d8808e0c4c7d2eb41f0775ce5fd2ae05db85e160cb8c82fe288045',
'87dd512f6e3260f26ecf25eca94e3bdceb62ecb538945c228f44c26bb23cbc37')))
LOW={'Normal':(1.,1.), 'Mild':(.98,.95), 'Mirrored':(.95,.98), 'Bilateral':(.965,.965),
     'Moderate':(.9,.9), 'Severe':(.8,.8)}
CAP=list(LOW)
P,F,Y,M,L,T,E,D=ALL=['Passive','Fixed','Phase','Nominal','Left','Right','Lead','Lag']
ACT=[Y,L,T,E,D]
GROUP=[19,15,6,2]
def sha(x):
    return hashlib.sha256(x if isinstance(x,bytes) else Path(x).read_bytes()).hexdigest()
def arr(x):
    return sha(np.ascontiguousarray(x).tobytes())
def js(x):
    return json.dumps(x,ensure_ascii=False,sort_keys=True,allow_nan=False,default=lambda v:v.item())
def hashobj(x):
    return sha(js(x).encode())
def get(path):
    return json.loads(Path(path).read_text())
def put(path,v,lock=False):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    data=v if isinstance(v,(str,bytes)) else js(v)+'\n'
    if isinstance(data,str):data=data.encode()
    if lock and path.exists():
        assert path.read_bytes()==data, str(path)+' is locked'
        return
    tmp=path.with_name('.'+path.name+'.'+str(os.getpid())+'.part')
    tmp.write_bytes(data)
    os.replace(tmp,path)
def table(path,rows,lock=False):
    import io
    s=io.StringIO()
    fields=dict.fromkeys(k for r in rows for k in r)
    w=csv.DictWriter(s,fieldnames=fields,lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    put(path,s.getvalue(),lock)
def active():
    if not __debug__ or os.environ.get('H2_ACTIVE')!='1' or os.getenv('H1_ACTIVE') or os.getenv('P0R_ACTIVE'):
        raise RuntimeError('Use the isolated H2 environment with assertions enabled')
    if (ROOT/'STOP').exists(): raise InterruptedError('H2 STOP')
def bank(name):
    assert name in ('train','wide','challenge')
    with np.load(S/(name+'.npz'),allow_pickle=False) as z:
        return {k:z[k] for k in ('state','history','source','fraction','tick','phase','split','start','end')}
def sources():
    rng=np.random.default_rng(5601)
    rows=[]
    for name,n in [('train',96),('wide',24),('challenge',12)]:
        z=bank(name)
        assert len(set(z['source']))==n and set(z['split'])=={name}
        bins=(6*z['fraction']).astype(int)
        ids=list(range(n))
        if name=='train':
            ids=[]
            for b in range(6):
                a=sorted(np.flatnonzero(bins==b),key=lambda i:z['source'][i])
                ids.extend(rng.choice(a,size=4,replace=False).tolist())
        for i in ids:
            rows.append(dict(split=name,index=i,source=int(z['source'][i]),bin=int(bins[i]),
              tick=int(z['tick'][i]),fraction=float(z['fraction'][i]),phase=float(z['phase'][i]),
              start_sha=arr(z['state'][i]),history_sha=arr(z['history'][i])))
    for k in ('source','start_sha'):assert len(set(r[k] for r in rows))==len(rows)==60
    return rows

def check(stage):
    active()
    for name,digest in FILES.items():assert sha(S/name)==digest,name
    w=Walker()
    m=w.m
    f=get(S/'physics.json')
    assert sha(SRC/'interval.cc')==f['engine'] and sha(KIT/'reference_subset.npz')==f['ref']
    for n,h in f['models'].items():assert sha(KIT/n)==h
    for n,h in f['interface'].items():assert sha(KIT/'tools'/(n+'.py'))==h
    assert arr(m.body_mass)==f['body'] and arr(m.actuator_gainprm)==f['gain'] and arr(m.jnt_range)==f['joints']
    assert m.opt.timestep==1/1200 and m.na==26 and m.nu==28 and mj.__version__==f['version']
    model={n:arr(getattr(m,n)) for n in ('actuator_gear','actuator_gainprm','actuator_biasprm','body_mass',
           'body_inertia','eq_data','eq_solref','eq_solimp','jnt_range','dof_damping','geom_friction','sensor_adr')}
    model.update(sensors=arr(w.h.si),dt=m.opt.timestep)
    names=[m.actuator(i).name for i in range(m.nu)]
    assert [names[i] for i in GROUP]==['glutmax_l','hamstrings_l','glutmax_r','hamstrings_r']
    assert [i for side in w.scale.ids for i,_ in side]==GROUP and names[26:]==['Exo_R','Exo_L']
    assert np.array_equal(m.actuator_actadr[:26],np.arange(26)) and np.all(m.actuator_gear[w.motors,0]==1)
    g=m.actuator_gainprm.copy()
    w.scale.set((.9,.8))
    g[GROUP,2]*=[.9,.9,.8,.8]
    assert np.array_equal(g,m.actuator_gainprm) and arr(m.actuator_biasprm)==model['actuator_biasprm']
    z=bank('train')
    w.hist[:]=1.
    w.reset(state=z['state'][0],history=z['history'][0])
    assert not w.hist.any() and arr(m.actuator_gainprm)==f['gain']
    w.path_width=67
    a,b=actor(S/'h1_selected.npz'),actor(S/'nominal.npz')
    x,v=w.obs(),w.device()
    assert x.shape==(67,) and v.shape==(4,) and x[64]==1.25
    np.testing.assert_allclose(v,np.r_[w.d.qpos[w.hp],w.d.qvel[w.hv]/6],atol=1e-6)
    assert forward(a,x).shape==(26,) and forward(b,v).shape==(2,)
    rows=sources()
    put(R/'sources.json',rows,True)
    info=dict(h1=BASE,added=7995392,assets=FILES,engine=sha(SRC/'interval.so'),physics=model,
              target=GROUP,names=names,source_lock=sha(R/'sources.json'),human_in=x.tolist(),device=v.tolist(),
              human_action=forward(a,x).tolist(),exo_action=forward(b,v).tolist(),mujoco=mj.__version__,numpy=np.__version__)
    put(R/'identity.json',info,True)
    put(R/(H+'.'+stage+'.json'),dict(identity=sha(R/'identity.json'),**info,host=H,python=sys.version,platform=platform.platform(),workers=N))
    print(stage,sha(R/'identity.json'),N,flush=True)

def schedules():
    return {c:np.asarray([profile(k/50,90,1-np.array(low)) for k in range(4500)]) for c,low in LOW.items()}
def gain(ctl):
    lr=np.array({L:[1.35,.65],T:[.65,1.35]}.get(ctl,[1.,1.]))
    return lr[::-1]/np.sqrt(np.mean(lr**2))
def init():
    global w,zs,pi,rhos,g0,b0
    active()
    w=Walker()
    zs={}
    w.human=actor(S/'h1_selected.npz')
    pi=actor(S/'nominal.npz')
    for a in (*w.human,*pi):a.flags.writeable=False
    rhos=schedules()
    g0=w.m.actuator_gainprm.copy()
    b0=w.m.actuator_biasprm.copy()

class Phase:
    """Right contact anchors cycle zero. The clock free-runs between causal updates."""
    def __init__(self,frac,feet,cfg,ctl):
        self.base=frac
        self.step=1/(50*cfg['period'])
        self.last=-10000
        self.edge=[-10000,-10000]
        self.prev=feet
        self.k0=0
        self.right=.125*cfg['sign']*np.array([1.,-1.])
        self.g=gain(ctl)
        self.bias={E:.065,D:-.065}.get(ctl,0.)
        self.ctl=ctl
    def action(self,k,feet):
        if self.ctl!=F:
            for side in (0,1):
                if feet[side] and not self.prev[side] and (k-self.edge[side])*self.step>=.5 and (k-self.last)*self.step>=.23:
                    self.base,self.k0,self.last,self.edge[side]=side*.5,k,k,k
                    break
        self.prev=feet
        fb=self.ctl!=F and (k-self.last)*self.step>1.25
        ph=(self.base+(k-self.k0)*self.step)%1.
        s=self.right*np.sin(2*np.pi*ph)
        if k>1000 and self.ctl in ACT[1:]:
            alpha=min(1.,(k-1000)/50)
            s=s+alpha*(self.g*self.right*np.sin(2*np.pi*(ph+self.bias))-s)
        return s,ph,fb

def uid(r):
    return '-'.join((r['split'],str(r['index']).zfill(2),r['cap'],r['ctl']))
def labels(c,a):
    return dict(cap=c,ctl=a)
def sim(row,cfg,limit=4500,probe=False):
    active()
    start=time.monotonic()
    split,i,ctl,cap=[row[k] for k in ('split','index','ctl','cap')]
    if split not in zs:zs[split]=bank(split)
    z=zs[split]
    assert z['source'][i]==row['source'] and arr(z['state'][i])==row['start_sha'] and arr(z['history'][i])==row['history_sha']
    w.reset_count=0
    w.target=1.25
    w.reset(state=z['state'][i],history=z['history'][i])
    w.path_width=67
    assert not w.hist.any() and w.k==0 and w.reset_count==1 and np.array_equal(g0,w.m.actuator_gainprm)
    assert np.array_equal(b0,w.m.actuator_biasprm)
    clock=Phase(z['fraction'][i],w.feet(),cfg,ctl)
    poses=[p0.pose(w)]
    qp=[w.d.qpos.copy()]
    times=[0.]
    buf=np.empty((24,68))
    # Only physical-step quantities needed for exact scoring are retained in RAM.
    act=np.empty((limit*24,26))
    a2=np.empty(limit*24)
    trace=[]
    joints=[w.m.joint('hip_flexion_'+s).dofadr[0] for s in 'rl']
    j=0
    power=np.zeros(2)
    min_t=np.zeros(2)
    max_t=np.zeros(2)
    prev=np.zeros(2)
    peak_slew=0.
    err=0.
    for k in range(limit):
        if not k%500: active()
        rho=rhos[cap][k]
        w.scale.set(rho)
        read=w.scale.ratios()
        x=w.obs()
        assert x[64]==1.25
        u=forward(w.human,x)
        device=w.device()
        a,ph,fb=clock.action(k,w.feet())
        if ctl==P:a=np.zeros(2)
        if ctl==M:a=forward(pi,device)
        done=w.step(raw=u,exo=a if ctl!=P else None,trace=buf)
        n=w.n
        sub=buf[:n]
        act[j:j+n]=sub[:,42:]
        a2[j:j+n]=sub[:,14]
        motor=sub[:,4:6]
        min_t=np.minimum(min_t,motor.min(0))
        max_t=np.maximum(max_t,motor.max(0))
        err=max(err,np.max(abs(motor-w.hist)),np.max(abs(4*w.d.ctrl[w.motors]-w.hist)))
        peak_slew=max(peak_slew,np.max(abs(motor[0]-prev))*50)
        assert np.all(motor==motor[0])
        prev=motor[0].copy()
        if ctl==P:assert not motor.any()
        work=sub[:,12:14]
        power+=[np.maximum(work,0).sum(),np.minimum(work,0).sum()]
        assert abs(sub[0,0]-w.t0-k/50)<1e-7 and abs(sub[-1,0]-w.t0-(j+n-1)/1200)<1e-7
        j+=n
        loads=p0.loads(w,check=probe and k%200==0)
        hip=np.array([loads[3],loads[11]])
        poses.append(p0.pose(w))
        qp.append(w.d.qpos.copy())
        times.append(w.elapsed)
        trace.append((w.out.copy(),n,w.feet(),w.hist.copy(),a,w.reason,rho,read,ph,fb,device,hip,
                      hip*w.d.qvel[joints],work.sum(0)*1200/n,u))
        if done:break
    t=dict(zip('interval steps feet cmd raw shield rho read phase fallback device hip hipPower power human'.split(),
               map(np.array,zip(*trace))))
    t.update(qpos=np.array(qp),time=np.array(times),pose=np.array(poses))
    act=act[:j]
    a2=a2[:j]
    for v in t.values():assert np.isfinite(v).all()
    np.testing.assert_allclose(t['read'],np.repeat(t['rho'][:,:,None],2,axis=2),rtol=0,atol=3e-16)
    np.testing.assert_allclose(a2,np.sum(act*act,axis=1),atol=1e-10)
    assert err<1e-6 and w.reset_count==1 and abs(times[-1]-j/1200)<1e-6
    r=p0.compute(dict(t,a2=a2),ctl!=P,False,1)
    np.testing.assert_allclose(power,[r['pos_work'],r['neg_work']],atol=1e-9)
    if limit==4500:assert r['completed'] or r['fall']
    muscle=np.add.reduceat(act*act,np.arange(0,j,24),axis=0)/1200
    target=muscle[:,GROUP].sum(1)
    other=np.delete(muscle,GROUP,axis=1).sum(1)
    total=np.add.reduceat(a2,np.arange(0,j,24))/1200
    np.testing.assert_allclose(total,target+other,atol=1e-12,rtol=0)
    t['I']=np.column_stack((total,target,other))
    t['muscle']=muscle
    t['motor']=t['interval'][:,3:5]
    rms=np.sqrt(np.average(t['motor']**2,axis=0,weights=t['steps']))
    r.update(row,id=uid(row),host=H,severe=bool(hard(r)),gap50=bool(r['gap']>50),actual_error=err,
             actual_slew=peak_slew,rmsR=rms[0],rmsL=rms[1],minR=min_t[0],minL=min_t[1],maxR=max_t[0],maxL=max_t[1],
             fallback=t['fallback'].mean() if ctl in ACT else None,
             active_ok=bool(r['motor']>1e-5) if ctl!=P else bool(not r['motor']),
             ramp=int((t['shield']&2>0).sum()),guard=int((t['shield']&4>0).sum()),limited=int((t['shield']&8>0).sum()),
             elapsed=time.monotonic()-start,controls=len(trace))
    if ctl!=P and not r['active_ok']:r['passed']=False
    for a,b in [(0,90),(0,5),(5,20),(0,20),(20,50),(50,60),(60,90),(20,90)]:
        l,h=a*50,b*50
        prefix='' if (a,b)==(0,90) else f'w{a}_{b}_'
        if prefix and (len(trace)<h or j<b*1200):continue
        h=min(h,len(trace))
        dx=t['pose'][h,0]-t['pose'][l,0]
        dur=times[h]-times[l]
        for name,val in zip(('J','J4','J22'),t['I'][l:h].sum(0)):
            r[prefix+name]=val/dx if dx>0 else None
            r[prefix+name+'_s']=val/dur
        r[prefix+'speed']=dx/dur
        r[prefix+'distance']=dx
        if dx>0:
            assert abs(r[prefix+'J4']+r[prefix+'J22']-r[prefix+'J'])<1e-9
            if not prefix:assert abs(r['J']-r['per_m'])<1e-9
    r['prefix']=hashobj({k:arr(t[k][:1000+int(k in ('qpos','time','pose'))]) for k in t})
    r['trajectory']=hashobj({k:arr(v) for k,v in t.items()})
    return r,t

