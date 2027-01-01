"""Audit simultaneous foot support in training trajectories and the seven development reference records."""
from host_gate import require_worker
require_worker()
from training_buffer import align
from stride_search import *
from gait import lowpass,IDS
STEPS=np.arange(-6,12)
SERIES=['leading','trailing','both','front_knee','back_knee','front_hip','back_hip','front_ankle','back_ankle']
def windows(F,angle,bw,limit):
    assert angle.shape==(len(F),2,3)
    on,hit=events(F)
    smooth=lowpass(F,15)/bw
    ang=lowpass(angle,6)
    out=[];which=[];indices=[];period=[]
    for j in [0,1]:
        k=1-j
        ids=np.flatnonzero(hit[:,j]);ids=ids[(ids>=limit[0])&(ids<=limit[1])]
        for u,v in zip(ids[:-1],ids[1:]):
            # Reject ambiguous or repeated contacts from the diagnostic, never from the official gate.
            if not (32<=v-u<=95 and hit[u:v,k].sum()==1 and not hit[u,k]):continue
            s=u+STEPS
            out.append(np.stack([smooth[s,j],smooth[s,k],on[s].all(1).astype(float),ang[s,j,1],ang[s,k,1],
                            ang[s,j,0],ang[s,k,0],ang[s,j,2],ang[s,k,2]]))
            which.append(j);indices.append(u);period.append(v-u)
    return np.array(out),np.array(which),np.array(indices),np.array(period)
def metrics(z):
    assert len(z) and z.shape[1:]==(len(SERIES),len(STEPS))
    lead,back,both=[z[:,k,:] for k in range(3)]
    contact=(STEPS>=0)&(STEPS<=10)
    # Integral of simultaneous force sharing. Debounced contact time alone includes lightly loaded toes.
    common=np.minimum(lead[:,contact],back[:,contact])
    return np.column_stack((both[:,contact].sum(1)*20.,(common>.2).sum(1)*20.,np.maximum(0.,common).sum(1)*20.,
        lead[:,6],back[:,6],back[:,9],lead[:,6:9].max(1),z[:,3,6],z[:,3,11],z[:,4,6]))
METRICS=['two_feet_ms','both_above_point_two_ms','less_loaded_bw_ms','initial','trailing_initial','trailing_60ms','early_peak','knee','knee_100ms','opposite_knee']
def subjects(root):
    from scipy.io import loadmat
    import gait
    ref=read('reference/dev_reference.json');assert len(IDS)==len(ref['records'])==7
    assert sha('reference/dev_reference.npz')==ref['reference_sha256']
    assert set(IDS).isdisjoint(gait.G['independent_ids'])
    assert sorted(r['id'] for r in ref['records'])==sorted(IDS)
    out=[]
    for r in ref['records']:
        i=r['id'];assert i in IDS
        path=Path(root)/f"p{i}export_T{gait.G['table2_trial']:02}.mat"
        assert sha(path)==r['source']==read(path.with_suffix('.json'))['sha256']
        z=loadmat(path,simplify_cells=True)
        assert z['FRAME_RATE']==120 and z['ANALOG_VIDEO_FRAME_RATIO']==10 and len(z['TIME'])==7200
        tm=np.arange(3000)/50.
        F=np.stack([np.pad(z[s+'FtForce1'][:,2],(12,0),mode='edge')[:72000].reshape(-1,24).mean(1) for s in 'rl'],axis=1)
        angles=np.array([[np.interp(tm,z['TIME'],z[s+'_'+j+'_angle'][:,0]) for j in ['hip','kne','ank']] for s in 'rl']).transpose(2,0,1)*[1,-1,1]
        bw=r['mass_kg']*9.81
        assert abs(F.sum(1).mean()/bw-r['force_mean_BW'])<1.e-10
        x,j,t,p=windows(F,angles,bw,(500,3000))
        assert len(x)>0
        stat=np.mean([metrics(x[j==side]).mean(0) for side in (0,1)],0)
        curves=np.stack([x[j==side].mean(0) for side in (0,1)])
        out.append(dict(n=len(x),all=int(sum(r['cycles'])),stats=stat,curve=curves))
    return out
def records(tag):
    assert require_worker() in ('A','B') and tag.startswith(('cycle-A-','cycle-B-')) and tag[8:].isdigit()
    d=Path('servers',tag[6],'output/candidates',tag)
    q=read(d/'search/summary.json')
    rec=read(Path('logs',tag[6]+'-candidates-'+tag+'-sync.json'))
    assert rec['verified'] and rec['files']['search/summary.json']==sha(d/'search/summary.json')
    assert q['spec']['split']=='train' and not q['ppo'] and q['spec']['mode']=='bare'
    assert q['proposal']==sha(d/'pre_ppo.npz')
    cases=[]
    for i in q['checked']:
        f=d/f'search/heldout/{i:02}.npz'
        u=read(f.with_suffix('.json'))
        assert u['split']=='train' and u['i']==i and i in read('queue/stride.json')['legal']
        assert u['hash']==arr(bank('train')['state'][i]) and u['archive']==sha(f)==rec['files'][str(f.relative_to(d))]
        if not u['ok'] or u['repeated'] or u['fall'] or not .81<=u['speed']<=.99 or u['clearance']<0.:continue
        with np.load(f) as b:
            y=b['qpos'];F=b['force'];heel=b['heel']
        assert len(F)==1110 and u['nsub']==26640
        ang=np.degrees(y[:,[6,11,12,23,28,29]].reshape(-1,2,3))*[1,-1,1]
        z,j,t,p=windows(F,ang,sim().mg,(500,1110))
        if not len(z):continue
        use=t[:,None]+STEPS
        hz=heel[use,j[:,None],2]
        assert hz.shape==use.shape
        height=np.stack([y[use,1],y[use,3],hz,heel[use,1-j[:,None],2],
          (heel[use,j[:,None],0]-heel[use,1-j[:,None],0])])
        cases.append((np.column_stack((np.full(len(z),i),j,t,p)),z,height.transpose(1,0,2)))
    assert len(cases)
    return q['proposal'],tuple(np.concatenate(a,0) for a in zip(*cases))
TAGS=[f'cycle-A-{i:05}' for i in [169,170,173,176,177,178,179,180,181,182,183,184,185,186]]+[f'cycle-B-{i:05}' for i in [59,60,61,62,63]]
def run(root):
    check()
    assert require_worker() in ('A','B')
    path=Path('logs/sharing');path.mkdir(exist_ok=True)
    assert not (path/'audit.json').exists()
    refs=subjects(root)
    human=np.mean([r['stats'] for r in refs],0)
    print('human',sum(r['n'] for r in refs),np.round(human,3))
    values=[];summaries=[];seen=set()
    for j,tag in enumerate(TAGS):
        code,(idx,z,kin)=records(tag)
        chosen=[]
        for k,(i,side,t,p) in enumerate(idx):
            key=code,int(i),int(side),int(t)
            if key not in seen:seen.add(key);chosen.append(k)
        summaries.append(dict(tag=tag,n=len(z),unique=len(chosen),policy=code))
        if chosen:values.append((np.column_stack([np.full(len(chosen),j),idx[chosen]]),z[chosen],kin[chosen]))
    ids,z,kin=[np.concatenate(a,0) for a in zip(*values)]
    stats=metrics(z)
    avg=stats.mean(0)
    percentile=np.percentile(stats,[0,5,25,50,75,95,100],axis=0)
    print('model',len(ids),np.round(avg,3));print('range',np.round(percentile[[0,3,-1]],3))
    compressed(path/'transfer.npz',ids=ids,curve=z,other=kin,metrics=stats)
    put(path/'audit.json',dict(scope='A1-R',train=True,reference='shared development subjects',ppo=False,additional=0,
         source=sha('src/share_window.py'),subjects=refs,model=summaries,avg=avg,human=human,percentiles=percentile,
         raw=sha(path/'transfer.npz'),labels=METRICS,phases=STEPS))
if __name__=='__main__':run(sys.argv[1])
