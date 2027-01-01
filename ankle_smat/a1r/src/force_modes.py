"""Identify stride portions that exhaust the error budget. All signals are archived training trials."""
from host_gate import require_worker
require_worker()
from stride_search import sim
from basis import *
from provenance import evidence_digest
from gait import lowpass,features,error
TAGS=['cycle-A-00185','cycle-B-00061','cycle-B-00066']
EDGES=[0,6,20,46,66,94,101]
def orthogonal(e):
    # Common load (vertical acceleration) and exchange between feet. This identity holds at every tick.
    assert e.shape[-1]==2 and np.isfinite(e).all()
    out=np.stack([e[...,0]+e[...,1],e[...,0]-e[...,1]],axis=-1)/np.sqrt(2.)
    np.testing.assert_allclose((out**2).sum(-1),(e**2).sum(-1),atol=1.e-12,rtol=1.e-12)
    return out
def decompose(F,Q,bw,goal,start=100):
    assert Q.shape==(len(F),2,3) and bw>0 and np.isfinite(Q).all()
    _,hit=events(F)
    measured=np.concatenate([lowpass(Q,6),lowpass(F,15)[:,:,None]/bw],axis=-1)
    template=np.full_like(F,np.nan,dtype=float)
    errors=[];cycles=[]
    for s in [0,1]:
        marks=np.flatnonzero(hit[:,s] & (np.arange(len(hit))>=start))
        assert len(marks)>1
        traces=[]
        for a,b in zip(marks[:-1],marks[1:]):
            t=np.arange(a,b+1)
            traces.append([np.interp(np.linspace(a,b,101),t,col) for col in measured[a:b+1,s].T])
            template[a:b,s]=np.interp(100.*np.arange(b-a)/(b-a),np.arange(101),goal[s,3])
        errors.append(np.mean(traces,axis=0)-goal[s])
        cycles.append(len(traces))
    er=np.array(errors)
    energy=np.stack([(er[:,:,u:v]**2).sum(2) for u,v in zip(EDGES[:-1],EDGES[1:])],-1)
    np.testing.assert_allclose(energy.sum(-1),(er**2).sum(-1))
    signs=measured[:,:,3]-template
    ix=np.flatnonzero(np.isfinite(signs).all(1))
    assert len(ix)>0
    mode=orthogonal(signs[ix])
    return er,energy,mode,cycles
def single(tag,ref,bw):
    root=Path('logs','impact-'+tag)
    h=read(root/'summary.json')
    assert h['source']==evidence_digest('src/impact_speed.py',h['source'],'impact')
    assert h['tag']==tag and h['split']=='train' and not h['ppo']
    st=read('logs/'+tag[6]+'-candidates-'+tag+'-sync.json')
    assert st['verified'] and st['files']['latest.npz']==h['policy']
    ids=read('queue/stride.json')['normal'][27:39]
    assert len(ids)==12 and ids==[r['i'] for r in h['records']]
    all_rows=[];motion=[];skip=[]
    for r in h['records']:
        i=r['i'];p=root/f'{i:02d}.npz'
        assert r['split']=='train' and r['hash']==arr(bank('train')['state'][i]) and r['archive']==sha(p)
        assert r['double_run'] and r['tag']==tag
        if not r['ok'] or r['repeated'] or r['clearance']<0.:
            skip.append(i);continue
        with np.load(p) as z:
            raw=z['force'];q=z['qpos'];heel=z['sites'][::24,:,0,:]
        assert len(q)==660 and len(raw)==24*len(q)
        f=raw[::24];a=np.degrees(q[:,[6,11,12,23,28,29]].reshape(-1,2,3))*[1.,-1.,1.]
        er,en,m,cyc=decompose(f,a,bw,ref['curves'])
        # Only the first four measures are used here. Unit legs do not enter any of the angle and force signals.
        x=features(a,f,heel,np.ones(2),bw/9.81,(2.,13.2))
        per=np.sqrt((er**2).mean(2))
        np.testing.assert_allclose(x['curves']-ref['curves'],er,atol=2.e-8)
        np.testing.assert_allclose(per,np.array(r['side'])[:,:4],atol=2.e-8)
        np.testing.assert_array_equal(x['strides'],cyc)
        sides=np.argmax(per,axis=0)
        values=[]
        for j in [1,3]:
            side=sides[j]
            z=en[side,j]
            assert z.sum()>0.
            values.append(dict(side=int(side),err=per[side,j],fraction=z/z.sum(),ratio2=z/(101.*ref['tol'][j]**2),
                endpoints=(er[side,j,[0,100]]**2).sum()/(101.*ref['tol'][j]**2)))
        all_rows.append(dict(i=i,cycles=cyc,speed=r['speed'],knee=values[0],vertical=values[1],mode=(m*m).sum(0),n=len(m)))
        motion.append(er)
    assert len(all_rows)+len(skip)==len(ids) and all_rows
    stats={}
    for j in ['knee','vertical']:
        stats[j]={k:np.median([r[j][k] for r in all_rows],axis=0) for k in ['err','fraction','ratio2','endpoints']}
    m=np.sum([r['mode'] for r in all_rows],0)
    stats.update(n=len(all_rows),common=m[0]/m.sum(),exchange=m[1]/m.sum(),cycles=sum(sum(r['cycles']) for r in all_rows),
                 ticks=sum(r['n'] for r in all_rows))
    return dict(tag=tag,source=sha(root/'summary.json'),omitted=skip,cases=all_rows,stats=stats),np.array(motion)
def report():
    require_worker('B')
    assert os.sched_getscheduler(0)==os.SCHED_IDLE and valid()==sha('inputs.lock.json')
    d=Path('logs/force-modes');d.mkdir(exist_ok=True)
    with lock(d/'writing.lock'):
        f=d/'summary.json';data=d/'residuals.npz'
        if f.exists():
            h=read(f)
            assert h['code']==sha(__file__) and h['raw']==sha(data) and h['input']==valid()
            for row in h['results']:assert row['source']==sha(Path('logs','impact-'+row['tag'],'summary.json'))
        else:
            ref=target();bw=sim().mg
            assert sim().bank is bank('train') and sim().suit is None
            out,mat=zip(*[single(tag,ref,bw) for tag in TAGS])
            compressed(data,**dict(zip(TAGS,mat)))
            put(f,dict(input=valid(),code=sha(__file__),raw=sha(data),edges=EDGES,split='train',reused=True,additional_substeps=0,
                       mode='bare',reference=sha('reference/dev_reference.npz'),results=out))
        for row in read(f)['results']:
            s=row['stats']
            print(row['tag'],s['n'],s['cycles'],'common',round(s['common'],4),'endpoint budget',round(s['vertical']['endpoints'],2))
            for k in ['vertical','knee']:
                print(k,round(s[k]['err'],4),'fraction',np.round(s[k]['fraction'],3),'tol^2',np.round(s[k]['ratio2'],2))
if __name__=='__main__':report()
