"""Substep-resolved loading of the original bare model. All runs start in the authorized training bank."""
from host_gate import require_worker
require_worker()
from training_buffer import align,serialize_sweep
from stride_search import *
from landing import snap,rewind,advance
import share_window as sw
def trace(e,w,n):
    d,m=e.d,e.m
    assert e.bank is bank('train') and not e.suit and not e.other_forces.any() and e.nsub==24
    assert m.opt.integrator==mj.mjtIntegrator.mjINT_EULER and abs(m.opt.timestep*1200-1)<1e-12
    assert np.isclose(m.body_mass.sum()*9.81,e.mg)
    feet=foot_ids(m)
    sites=[m.site(s+'_'+k+'_btm').id for s in 'rl' for k in ('heel','toe')]
    net=load()[1].actor;w=align(w)
    q=[];a=[];f=[];t=[];h=[];p=[];velocity=[];mus=[];pitch=[]
    gap=clear(d.qpos)
    for j in range(n):
        u=net(w,obs(e));a.append(u)
        q.append(d.qpos.copy())
        d.ctrl[:]=.5+.5*np.clip(u,-1.,1.)
        e.min_gap=clear(d.qpos)
        for k in range(24):
            p.append(d.qpos[[1,3,11,28,12,29,6,23]])
            velocity.append(d.qvel[[1,3,11,28,12,29,6,23]])
            if k%4==0:mus.append(d.act.copy())
            d.qfrc_applied[:]=0.
            mj.mj_step(m,d)
            f.append(vertical(m,d,feet))
            t.append(d.subtree_com[0].copy())
            h.append(d.site_xpos[sites].copy())
            pitch.append(d.xmat[[m.body('calcn_'+s).id for s in 'rl'],6])
            e.integral+=float(d.act@d.act)*DT
            e.min_gap=min(e.min_gap,clear(d.qpos))
            e.fell=bool(d.qpos[e.height]<.70)
            if e.fell:break
        advance(e)
        if not np.isfinite(d.qvel).all() or d.warning.number.any():raise ArithmeticError(e.tick)
        gap=min(gap,e.min_gap)
        if gap< -1.e-8 or e.fell:break
    return dict(qpos=np.array(q),action=np.array(a),force=np.array(f),com=np.array(t),sites=np.array(h).reshape(-1,2,2,3),
          coord=np.array(p),velocity=np.array(velocity),activation=np.array(mus),pitch=np.array(pitch)),float(gap)
def run(job):
    tag,i,w,n,folder=job
    assert i in read('queue/stride.json')['normal']
    base=Path(folder)/f'{i:02}';file=base.with_suffix('.npz');log=base.with_suffix('.json')
    if log.exists():
        r=read(log)
        assert r['source']==sha('src/impact_speed.py') and r['archive']==sha(file) and r['policy']==[arr(x) for x in w]
        return r
    e=sim();restore(e,i)
    data,gap=trace(e,w,n)
    r,x=serialize_sweep((i,n,w,True))
    assert r['split']=='train' and r['nsub']==len(data['force']) and r['hash']==arr(e.bank['state'][i]) and gap==r['clearance']
    np.testing.assert_array_equal(x['qpos'],data['qpos'])
    np.testing.assert_array_equal(x['action'],data['action'])
    np.testing.assert_allclose(x['force'],data['force'][::24],atol=1.e-7,rtol=1.e-9)
    np.testing.assert_allclose(x['heel'],data['sites'][::24,:,0,:],atol=1.e-9,rtol=0)
    compressed(file,**data)
    row=dict(r,archive=sha(file),source=sha('src/impact_speed.py'),policy=[arr(x) for x in w],tag=tag,double_run=True)
    put(log,row);return row
def project(data,bw):
    # Measure force at each actual 1,200 Hz sample. Find an independent 20 N crossing before each confirmed event.
    f=data['force'];L=len(f)
    assert not L%24
    force=f/bw
    on,hits=events(f[::24])
    k=-np.degrees(data['coord'][:,2:4]);v=-np.degrees(data['velocity'][:,2:4])
    h=data['sites'][:,:,:,2];vel=np.gradient(h,DT,axis=0);z=data['com'][:,2];vz=np.gradient(z,DT)
    axis=np.degrees(data['coord'][:,4:6]);sag=np.degrees(data['coord'][:,6:8])
    rows=[];missed=[]
    for s in range(2):
        u=1-s
        marks=np.flatnonzero(hits[:,s])
        for m in marks[marks>=120]:
            at=int(m*24)
            if at+361>=L:continue
            contact=f[:,s]>=P['gate']['contact_N']
            assert contact[at-24] and contact[at]
            crossing=np.flatnonzero(~contact[at-192:at-24])
            if not len(crossing):missed.append([int(m),s]);continue
            b=int(at-192+crossing[-1]+1)
            idx=b+np.arange(-240,361)
            assert idx[0]>0 and contact[b] and not contact[b-1]
            toe=bool(h[b,s,1]<h[b,s,0])
            foot=int(toe)
            lead=force[idx,s];rear=force[idx,u]
            # All velocities use adjacent physical samples. In the first 100 ms an impulse check uses actual COM displacement.
            integral=(force[b:b+120].sum() - 120.)*9.81*DT
            change=((z[b+120]-z[b+119])-(z[b]-z[b-1]))/DT
            point=np.column_stack([lead,rear,vz[idx],vel[idx,s,0],vel[idx,s,1],k[idx,s],k[idx,u],v[idx,s],v[idx,u],
                   axis[idx,s],axis[idx,u],sag[idx,s],sag[idx,u],z[idx],h[idx,s,0],h[idx,s,1],data['coord'][idx,1]])
            act=data['activation'][idx//4].reshape(len(idx),2,13)[:,[s,u]]
            rows.append((s,m,b,float(integral-change),foot,point,act))
    return rows,missed
def describe(rows):
    assert rows
    wave=np.stack([r[5] for r in rows])
    k=240
    a=wave[:,k:k+48]
    points=wave[:,k-1]
    ix=np.arange(len(points));toe=np.array([r[4] for r in rows])
    V=points[ix,3+toe];err=np.abs([r[3] for r in rows])
    stats=np.column_stack([toe,V,points[:,2],points[:,5],points[:,7],points[:,9],a[:,:,0].max(1),np.mean(a[:,:,0],1),
        wave[:,k+72,1],wave[:,k+48,2],np.array([(24*t-b)*DT for _,t,b,*_ in rows]),points[:,6]])
    return dict(n=len(rows),max_balance=float(err.max()),mean_balance=float(err.mean()),values=np.mean(stats,0),quantiles=np.percentile(stats,[10,50,90],axis=0),
        labels=['toe_lower','heel_or_toe_velocity','com_velocity','knee','knee_velocity','ankle','peak40','avg40','opposite60','com40','delay','opposite_knee'])
def audit(tag,workers):
    assert require_worker() in ('A','B')
    path=Path('servers',tag[6],'output/candidates',tag,'latest.npz')
    w=weights(path)
    assert sha(path)==read('logs/'+tag[6]+'-candidates-'+tag+'-sync.json')['files']['latest.npz']
    d=Path('logs','impact-'+tag);d.mkdir(exist_ok=True)
    ids=read('queue/stride.json')['normal'][27:39]
    check()
    trials=list(workers.map(run,[(tag,i,w,660,d) for i in ids]))
    rows=[];missing=[];order=[]
    for r in trials:
        if not r['ok'] or r['repeated'] or r['clearance']<0.:continue
        with np.load(d/f"{r['i']:02}.npz") as z:
            hits,m=project(z,sim().mg)
        rows.extend(hits);missing.extend(m);order.extend([r['i']]*len(hits))
    summary=describe(rows)
    compressed(d/'aligned.npz',ids=order,info=np.array([r[:5] for r in rows]),raw=[r[5] for r in rows],activation=[r[6] for r in rows])
    put(d/'summary.json',dict(split='train',tag=tag,policy=sha(path),nsub=sum(2*r['nsub'] for r in trials),records=trials,summary=summary,
        missing=missing,source=sha('src/impact_speed.py'),trace=sha(d/'aligned.npz'),ppo=False))
    print(tag,summary['n'],len(missing),summary['max_balance'],np.round(summary['values'],4),flush=True)
if __name__=='__main__':
    with concurrent.futures.ProcessPoolExecutor(5,mp_context=multiprocessing.get_context('fork'),initializer=init_worker) as pool:
        for name in ['cycle-A-00185','cycle-B-00061','cycle-B-00066']:audit(name,pool)
