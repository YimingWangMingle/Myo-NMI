"""Locked dev reference. No loading of the independent participant directory."""
from trials import *
REF=ROOT/'reference'
G=P['gates']['human']
LABELS=G['components']
IDS=G['development_ids']
RULE=dict(time='50 Hz grid; interpolation of 120 Hz video; centered 20 ms analog bins before sampling',
          filter='symmetric 21-tap windowed sinc (Hamming), reflected endpoints; angles 6 Hz, force 15 Hz; raw GRF for events',
          step='fore-aft distance between ipsilateral and contralateral heel at detected onset, divided by ipsilateral leg length',
          length='median hip-knee plus knee-ankle distances at video/control rate',
          axes='hip flexion positive, knee flexion positive after sign inversion on both, ankle dorsiflexion positive; no zero-offset correction',
          reference='60 s treadmill per participant; primary complete cycles 10 s to last sample; target simulation 10-90 s on level ground',
          contact='20 N, causal two-frame debounce, onset time at confirmation; same on both. One stride between successive onsets.',
          period='120 / mean stride seconds per side; stance by sample fraction in each cycle; compare worse side',
          tolerance='linear p90 of 7 leave-one-subject-out errors against equally weighted other participants',
          limitations='Different devices, markers and model coordinates; no EMG and no worn-device reference. GRF denominator uses total simulation mass.')
def lowpass(x,hz):
    t=np.arange(-10,11,dtype=float);kernel=np.sinc(2*hz/HZ*t)*np.hamming(len(t));kernel/=kernel.sum()
    return np.apply_along_axis(lambda y:np.convolve(np.pad(y,10,mode='reflect'),kernel,'valid'),0,x)
def features(ang,F,heels,leg,kg,window):
    on,hits=events(F)
    x=np.concatenate([lowpass(ang,6),lowpass(F,15)[:,:,None]/(kg*9.81)],axis=2)
    curves=[];scalar=[];counts=[];other=[]
    for side in range(2):
        idx=np.flatnonzero(hits[:,side])
        idx=idx[(idx>=round(window[0]*HZ))&(idx<=round(window[1]*HZ))]
        if len(idx)<2:return None
        signal=[];stat=[]
        for a,b in zip(idx[:-1],idx[1:]):
            signal.append([np.interp(np.linspace(a,b,101),np.arange(a,b+1),y) for y in x[a:b+1,side].T])
            delta=heels[a,side]-heels[a,1-side]
            stat.append([(b-a)/HZ,delta[0]/leg[side],on[a:b,side].mean(),abs(delta[1]),on[a:b].all(axis=1).mean()])
        avg=np.mean(stat,axis=0)
        curves.append(np.mean(signal,axis=0));counts.append(len(signal))
        scalar.append([120/avg[0],avg[1],avg[2]])
        other.append(avg[3:])
    return dict(curves=np.array(curves),scalars=np.array(scalar),strides=np.array(counts),width_double=np.array(other))
def mean(samples):
    return {k:np.mean([a[k] for a in samples],axis=0) for k in ['curves','scalars','width_double']}
def error(a,b):
    rmse=np.sqrt(np.mean((a['curves']-b['curves'])**2,axis=-1))
    per_side=np.c_[rmse,np.abs(a['scalars']-b['scalars'])]
    if not np.isfinite(per_side).all():raise ValueError('invalid comparison')
    return per_side,np.max(per_side,axis=0)
def human(i):
    from scipy.io import loadmat
    if i not in IDS:raise ValueError('sealed')
    trial=G['table2_trial']
    path=REF/'development'/f'p{i}export_T{trial:02}.mat'
    src=read(path.with_suffix('.json'));assert src['sha256']==sha(path) and src['id']==i and src['trial']==trial
    z=loadmat(path,simplify_cells=True)
    assert z['FILE_NAME'].lower().endswith(f'p{i}_trial{trial}.c3d')
    assert z['FRAME_RATE']==120 and z['ANALOG_VIDEO_FRAME_RATIO']==10
    ns=len(z['TIME']);assert ns==7200
    times=np.arange(60*HZ)/HZ
    assert np.allclose(z['TIME'],np.arange(ns)/120,atol=1e-5)
    mass=float(z['subjectMass'])
    def video(name):return np.stack([np.interp(times,z['TIME'],y) for y in z[name][:,:3].T],axis=1)
    a=[];f=[];h=[];leg=[]
    for s in 'rl':
        a.append(np.stack([video(s+'_'+j+'_angle')[:,0] for j in ('hip','kne','ank')],axis=1)*[1,-1,1])
        raw=z[s+'FtForce1'][:,2]
        assert len(raw)==72000
        f.append(np.pad(raw,(12,0),mode='edge')[:72000].reshape(-1,24).mean(axis=1))
        heel=video(s.upper()+'CAL_pos_proc')
        h.append(heel[:,[1,0]]*[-1,1])
        hip,knee,ank=[video(s+n+'ProxEndPos') for n in ('Th','Sh','Ft')]
        leg.append(np.median(np.linalg.norm(hip-knee,axis=1)+np.linalg.norm(knee-ank,axis=1)))
    a,f,h=[np.stack(x,axis=1) for x in [a,f,h]]
    if not all(np.isfinite(x).all() for x in [a,f,h,leg]):raise ValueError('missing values')
    mean_bw=f.sum(axis=1).mean()/(mass*9.81)
    assert .8<mean_bw<1.2 and min(leg)>.55 and max(leg)<1.2
    segments=[features(a,f,h,leg,mass,win) for win in [(10,60),(0,10)]]
    assert all(x is not None for x in segments)
    return segments,dict(id=i,source=sha(path),height_m=float(z['subjectHeight']),mass_kg=mass,leg_m=leg,
                  force_mean_BW=mean_bw,cycles=segments[0]['strides'],early=segments[1]['strides'])
def build():
    info=read(REF/'condition.json')
    assert info['selected'][0]=='5' and info['selected'][1]=='0.9' and info['selected'][2]=='Preferred Walking'
    assert set(IDS).isdisjoint(G['independent_ids']) and len(G['independent_ids'])>=3
    subjects=[];records=[]
    for i in IDS:
        both,summary=human(i);subjects.append(both);records.append(summary)
    meta=dict(protocol=sha(HERE/'protocol.yaml'),processing=sha(__file__),records=records,condition=info,rule=RULE)
    store={}
    for j,name in enumerate(('steady','early')):
        samples=[person[j] for person in subjects]
        avg=mean(samples)
        for k in avg:
            store[name+'_'+k]=avg[k]
            store[name+'_subjects_'+k]=np.stack([v[k] for v in samples])
        diff=np.stack([error(item,mean(samples[:i]+samples[i+1:]))[1] for i,item in enumerate(samples)])
        tol=np.percentile(diff,90,axis=0,method='linear')
        meta[name]=dict(tolerance=dict(zip(LABELS,tol)),loo_worse=diff,n=len(samples))
        store[name+'_tol']=tol
        print(name,dict(zip(LABELS,np.round(tol,4).tolist())),avg['scalars'])
    out=REF/'dev_reference.npz'
    compressed(out,**store)
    meta['reference_sha256']=sha(out)
    put(REF/'dev_reference.json',meta)
def target(name='steady'):
    p=REF/'dev_reference.npz'
    if sha(p)!=read(REF/'dev_reference.json')['reference_sha256']:raise ValueError('reference drift')
    with np.load(p) as z:
        return {k:z[name+'_'+k] for k in ('curves','scalars','tol','width_double')}
def from_sim(z,mass,window=(10,90)):
    p=z['points'];q=z['qpos']
    angles=np.degrees(q[:,[[6,11,12],[23,28,29]]])*np.array([1,-1,1])
    heel=p[:,[4,9],:2]
    leg=np.median(np.linalg.norm(p[:,[1,6]]-p[:,[2,7]],axis=2)+np.linalg.norm(p[:,[2,7]]-p[:,[3,8]],axis=2),axis=0)
    return features(angles,z['vgrf_N'],heel,leg,mass,window)
def compare(z,mass,window=(10,90),name='steady'):
    if len(z['qpos'])<max(30,int(HZ*window[0])):return None
    a=from_sim(z,mass,window)
    if a is None:return None
    b=target(name);side,worst=error(a,b)
    return dict(**a,per_side=side,worst=worst,over=worst>b['tol'])
def condition(rows):
    n=len(rows);g=[x for x in rows if x['strict']]
    walk=n==24 and len(g)>=22 and not any(r['hard'] for r in rows)
    out=dict(n=n,strict=len(g),fall=sum(int(r['fall']) for r in rows),hard=sum(int(r['hard']) for r in rows),
             walk=walk,gait=False)
    if not g or any(x.get('steady') is None for x in g):return out
    tol=target()['tol'];all_err=np.array([x['steady']['worst'] for x in g])
    med=np.median(all_err,axis=0)
    out.update(median=med,over=np.mean(all_err>tol,axis=0),gait=bool(np.all(med<=tol)))
    return out
if __name__=='__main__':build()
