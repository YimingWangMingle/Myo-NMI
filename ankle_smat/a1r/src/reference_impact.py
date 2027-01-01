"""Native-rate development reference for pre-contact diagnostics only. Does not alter event timing in the evaluator."""
from host_gate import require_worker
require_worker()
from basis import *
import gait
def sustained(force,levels=20.,count=4):
    active=(force>=levels).astype(int)
    filled=np.convolve(active,np.ones(count,dtype=int),mode='valid')==count
    starts=np.flatnonzero(np.diff(filled.astype(int),prepend=0)==1)
    return starts[(starts>200)&(starts+360<len(force))]
def estimate(total):
    # Integration constant is fixed by zero net vertical travel over the local ipsilateral cycle.
    a=9.81*(total-np.mean(total))
    velocity=np.r_[0.,np.cumsum(a[:-1])]*DT
    return velocity-velocity.mean()
def subject(r,root):
    from scipy.io import loadmat
    i=r['id'];assert i in gait.IDS and i not in gait.G['independent_ids']
    path=Path(root)/f"p{i}export_T{gait.G['table2_trial']:02}.mat"
    assert sha(path)==r['source']==read(path.with_suffix('.json'))['sha256']
    z=loadmat(path,simplify_cells=True)
    assert z['FRAME_RATE']==120 and z['ANALOG_VIDEO_FRAME_RATIO']==10 and len(z['TIME'])==7200
    F=np.stack([z[s+'FtForce1'][:,2] for s in 'rl'],axis=1)
    T=np.arange(len(F))*DT
    pos=np.array([np.interp(T,z['TIME'],z[s+'CAL_pos_proc'][:,2]) for s in 'RL']).T
    angle=np.array([np.interp(T,z['TIME'],-z[s+'_kne_angle'][:,0]) for s in 'rl']).T
    bw=r['mass_kg']*9.81
    g=F/bw;assert np.isfinite(g).all() and len(g)==72000
    out=[]
    for j in [0,1]:
        starts=sustained(F[:,j])
        raw=[];use=0
        for k in range(1,len(starts)-1):
            a,t,b=starts[k-1:k+2]
            if t<12000:continue
            use+=1
            if not 724<b-t<2400 or not 724<t-a<2400:continue
            # Integrate between the two adjacent swing midpoints.
            first=(t+a)//2;last=(t+b)//2
            total=g[first:last].sum(1)
            vel=estimate(total)
            idx=t+np.arange(-240,361)
            raw.append(np.column_stack([g[idx,j],g[idx,1-j],vel[idx-first],pos[idx,j],angle[idx,j],angle[idx,1-j]]))
        assert raw
        out.append(dict(available=use,n=len(raw),curve=np.mean(raw,0),first_avg=float(np.mean(np.stack(raw)[:,240:288,0])),
            first_peak=float(np.mean(np.stack(raw)[:,240:288,0].max(1)))))
    return out
def summary(curve):
    k=240
    return np.r_[curve[k:k+48,0].mean(),curve[k:k+48,0].max(),curve[k+72,1],
               (curve[k-12,3]-curve[k-48,3])/(36.*DT),curve[k,2],curve[k+48,2],curve[k,4:6]]
def run(root):
    from stride_search import sim
    assert require_worker() in ('A','B')
    path=Path('logs/native');path.mkdir(exist_ok=True)
    ref=read('reference/dev_reference.json')
    assert sha('reference/dev_reference.npz')==ref['reference_sha256'] and len(ref['records'])==7
    assert sorted(t['id'] for t in ref['records'])==sorted(gait.IDS)
    sub=[subject(r,root) for r in ref['records']]
    x=np.asarray([[r['curve'] for r in items] for items in sub])
    assert x.shape==(7,2,601,6)
    mean=x.mean((0,1));avg=summary(mean)
    results=[]
    for tag in ('cycle-A-00185','cycle-B-00061','cycle-B-00066'):
        p=Path('logs','impact-'+tag)
        r=read(p/'summary.json');assert r['trace']==sha(p/'aligned.npz') and r['source']==sha('src/impact_speed.py')
        with np.load(p/'aligned.npz') as data:
            a=data['raw'];act=data['activation'];times=data['info']
        assert r['summary']['max_balance']<.002 and len(a)==len(times)
        valid=(a[:,240:244,0]*sim().mg>=20.).all(1)&(times[:,4]==0)
        w=a[valid][:,:,[0,1,2,14,5,6]].mean(0);record=summary(w)
        assert valid.sum()>50
        results.append(dict(tag=tag,admitted=int(sum(valid)),total=len(valid),source=sha(p/'summary.json'),curve=w,summary=record))
        print(tag,sum(valid),np.round(record,3),flush=True)
    compressed(path/'subjects.npz',x=x)
    put(path/'summary.json',dict(development=True,n=7,reference=sha('reference/dev_reference.npz'),source=sha('src/reference_impact.py'),
        observations=sum(t['n'] for m in sub for t in m),available=sum(t['available'] for m in sub for t in m),
        mean=mean,summary=avg,network=results,trace=sha(path/'subjects.npz'),ppo=False,
        labels=['force40','avg_curve_peak40','opposite60','calcaneus_velocity_40_to_10ms_before','estimated_v0','estimated_v40','front_knee','rear_knee']))
    print('human',np.round(avg,3),flush=True)
if __name__=='__main__':run(sys.argv[1])
