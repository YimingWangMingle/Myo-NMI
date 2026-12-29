"""Training-set action sensitivity. This never modifies a candidate or enters its evaluation."""
from evaluate import *
TESTS=('unchanged','tibant_off','plantar_on','both')
N=5
def check(e,idx,which,w):
    h=host()[0]
    m=e.m;d=e.d;e.reset(idx)
    take=[m.joint('ankle_angle_'+s).qposadr[0] for s in 'rl']
    lower,upper=m.joint('ankle_angle_r').range
    np.testing.assert_array_equal(m.joint('ankle_angle_l').range,[lower,upper])
    names={(m.actuator(i).name):i for i in range(m.nu)}
    q0=d.qpos[take].copy();v0=d.qvel[take].copy()
    side=int(np.argmax(q0+.04*v0))
    leg='rl'[side];channels=[names[k+'_'+leg] for k in ['gastroc','soleus','tibant']]
    initial=d.act[channels].copy()
    high=q0.copy();low=high.copy();t0=None
    for tick in range(N):
        x=e.observe();x[64]=.90
        a=h.actor(w,x)
        if tick==0:
            base=.5+.5*a[channels]
            if which in ('plantar_on','both'):a[channels[:2]]=1.
            if which in ('tibant_off','both'):a[channels[2]]=-1.
        d.ctrl[:]=np.clip(.5+.5*a,0.,1.)
        for _ in range(e.nsub):
            d.qfrc_applied[:]=0
            mj.mj_step(m,d)
            q=d.qpos[take];high=np.maximum(q,high);low=np.minimum(q,low)
            if t0 is None and (q[side]>upper+1.e-8 or q[side]<lower-1.e-8):t0=float(d.time)
        mj.mj_forward(m,d);e.tick+=1
        y=d.body('pelvis').xpos[1];e.vy=.96*e.vy+.04*(y-e.prev_y)*HZ;e.prev_y=y
        assert np.all(np.isfinite(d.qpos)) and not np.any(d.warning.number)
    return dict(index=idx,probe=which,side=leg,q0_deg=np.degrees(q0[side]),v0_deg_s=np.degrees(v0[side]),
                initial_valid=bool((q0>=lower).all() and (q0<=upper).all()),activation_0=initial.tolist(),excitation_0=base.tolist(),
                first_over_ms=None if t0 is None else 1e3*t0,peak_deg=np.degrees(high[side]),
                hard=bool((high>upper+1.e-8).any() or (low<lower-1.e-8).any()))
def run(which):
    preflight();field()
    if which=='h1':p=A0/'checkpoints/human.npz'
    else:
        if not which.startswith('sequential-') or not which.endswith('-bare') or '/' in which:raise ValueError('bare only')
        p=STAGE/'checkpoints/A'/which/'latest.npz'
        assert read(STAGE/'evaluation/A'/which/'gate.json')['weights']==sha(p)
    w=actor_weights(p)
    b=bank('train');e=environment('bare',b)
    records=[[check(e,i,x,w) for x in TESTS] for i in range(len(b['state']))]
    assert len(records)==96
    valid=[r for r in records if r[0]['initial_valid']]
    stats=dict(variant=which,seed='deterministic',policy=sha(p),protocol=sha(HERE/'protocol.yaml'),
      bank=sha(SEED/'train.npz'),source=sha(__file__),selection=False,valid=len(valid),all_starts=len(records),
      treatment='one 20 ms excitation command on projected leading ankle, resume policy for 80 ms',
      total_steps=N*len(TESTS)*len(records),initial_invalid=[r[0]['index'] for r in records if not r[0]['initial_valid']],
      counts=[dict(probe=x,over_at_valid_start=sum(int(r[j]['hard']) for r in valid),
                recovered=[r[0]['index'] for r in valid if r[0]['hard'] and not r[j]['hard']],
                new_errors=[r[0]['index'] for r in valid if not r[0]['hard'] and r[j]['hard']]) for j,x in enumerate(TESTS)])
    dst=STAGE/'evaluation/diagnostics'/which
    table(dst/'onset.csv',[s for r in records for s in r])
    put(dst/'onset.json',stats)
    print(which,stats['valid'],stats['counts'])
if __name__=='__main__':
    run(sys.argv[1])
