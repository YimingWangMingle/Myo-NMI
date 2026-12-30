"""A bilateral regularizer on hidden-layer regression, never on physics states or pooled PPO samples."""
import precursor as base
from precursor import *
def reflect(x):
    # Local model axes are identical on the two sides at neutral pose. Reflect angular axes X/Z.
    a=np.asarray(x)
    assert a.shape[-1]==67 and np.isfinite(a).all()
    b=a.copy()
    for start in [0,16]:
        idx=start+np.arange(12)
        b[...,idx]=a[...,start+(np.arange(12)^1)]
        b[...,start+np.array([2,3,6,7,12,13])]*=-1
    b[...,[33,65,66]]*=-1
    b[...,34:47]=a[...,47:60];b[...,47:60]=a[...,34:47]
    b[...,60:64]=a[...,[61,60,63,62]]
    return b
def check_order():
    e=sim();m=e.m
    assert list(e.pi)==[29,12,24,7,23,6,25,8,28,11,30,13,4,5,3,1]
    assert list(e.vi)==list(e.pi[:-1])+[0,1,2] and list(e.si)==[0,2,1,3]
    assert load()[1].PARAMS['observation_sensor_keys']==['r_foot','l_foot','r_toes','l_toes']
    assert all(m.actuator(j).name[:-2]==m.actuator(13+j).name[:-2] for j in range(13))
    d=mj.MjData(m);mj.mj_forward(m,d)
    for name,axis in [('hip_adduction',0),('hip_rotation',2),('hip_flexion',1),('knee_angle',1),('ankle_angle',1),('mtp_angle',1)]:
        axes=np.array([d.xaxis[m.joint(name+'_'+s).id] for s in 'rl'])
        assert np.all(np.abs(axes[:,axis])>.999) and np.dot(axes[0],axes[1])>.999
    for name,axis in [('pelvis_tz',1),('pelvis_ty',2),('pelvis_rotation',2),('pelvis_tilt',1),('pelvis_list',0)]:
        assert abs(d.xaxis[m.joint(name).id,axis])>.999
    assert abs(d.site('r_heel_btm').xpos[1]+d.site('l_heel_btm').xpos[1])<.001
def supervised(w,data,delay,strength):
    check_order()
    signals=[];labels=[];events=[]
    for r,x,q in data:
        assert r['split']=='train' and len(x)==len(q)==r['steps'] and r['hash']==arr(bank('train')['state'][r['i']])
        np.testing.assert_allclose(q,x[:,[1,0]],rtol=0.,atol=1.e-7)
        hit=r['clearance']< -1.e-8
        y=hazard(q,hit,delay)
        if hit:events.append(dict(i=r['i'],time=r['steps']/HZ,limb=int(q[-1].argmax()),last=q[-min(delay+1,len(q)):]))
        signals.append(x);labels.append(y)
    X=np.vstack(signals);Y=np.vstack(labels);m=len(X)
    a=features_at(w,X);b=features_at(w,reflect(X))
    np.testing.assert_array_equal(X,reflect(reflect(X)))
    h=np.concatenate([a,b]);lab=np.concatenate([Y,Y[:,::-1]])
    assert m>512
    out=[];stats=[]
    for j in range(2):
        t=lab[:,j];factor=1+strength*t[:,0]**2
        # Opposite-side examples serve as a soft penalty. The bilateral model is not assumed to be exactly symmetric.
        factor[m:]*=.62
        mat=factor[:,None]*h
        beta=np.linalg.solve(h.T@mat+np.eye(h.shape[1])*(.00016*m),mat.T@t)
        pred=h@beta
        rare=t[:,0]>.75;typical=t[:m,0]<.01
        stats.append(dict(rare=int(rare[:m].sum()),reflected=int(rare[m:].sum()),response=float(np.mean(pred[rare,0])) if rare.any() else None,
            retained=float(np.sqrt(np.mean(pred[:m,0][typical]**2))) if typical.any() else None))
        out.append(beta)
    return np.stack(out,1),dict(crossings=events,frames=m,coverage=stats,regularization='reflected hidden features',reflected_physical_frames=0)
def plan(path,v,seed,j):
    a=base.strategy(path,v,seed,j)
    a.update(augmentation=sha('src/paired_risk.py'),lookahead=[4,3,6,5][(j//2)%4],priority=[34.,80.,16.,54.][j%4])
    return a
