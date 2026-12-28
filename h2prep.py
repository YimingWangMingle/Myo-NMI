"""Train-source calibration only. Development outcomes are not read here."""
from h2core import *
import multiprocessing as mp
Q=R/'pre'
Q.mkdir(exist_ok=True)
def period(row):
    task=dict(row,**labels('Normal',P))
    path=Q/(uid(task)+'.json')
    key=hashobj([task,sha(SRC/'h2core.py'),sha(R/'identity.json')])
    if path.exists() and get(path)['key']==key:return get(path)
    r,t=sim(task,dict(period=1.,sign=1),probe=True)
    right=np.flatnonzero(np.diff(t['feet'][:,0])==1)+2
    contacts=[]
    for k in right:
        if not contacts or k-contacts[-1]>=25:contacts.append(int(k))
    dt=np.diff(contacts)/50
    v=t['device'][:,2:]*6.
    data=dict(key=key,metrics=r,intervals=dt[(dt>=.5)&(dt<=2.)].tolist(),contacts=contacts,
              velocity_R_minus_L=(v[:,0]-v[:,1]).tolist())
    put(path,data)
    return data
def estimate():
    rows=[r for r in get(R/'sources.json') if r['split']=='train']
    with mp.Pool(N,init) as p:
        results=p.map(period,rows,chunksize=1)
    dt=[v for r in results for v in r['intervals']]
    sec=float(np.median(dt))
    assert .5<=sec<=2.
    align=[]
    for r in results:
        v=np.asarray(r['velocity_R_minus_L'])
        x=np.sin(2*np.pi*(r['metrics']['fraction']+np.arange(len(v))/(50*sec)))
        align.append(float(np.dot(x,v)))
    cfg=dict(period=sec,sign=1 if sum(align)>=0 else -1,calibration_n=len(rows),cycles=len(dt),
             signed_alignment=sum(align),alignment_rule='sign of projections on R-L hinge velocity on train Passive',
             period_rule='median intervals of right contact onsets, 0.5 s debounce and 0.5 to 2 s valid range',
             control='0.5 Nm R sine, L negative, contact clock R0 L0.5 debounce 0.5T simultaneous veto 0.23T timeout 1.25T',
             lead_lag=.065,LR=[1.35,.65],blend=[20,21],amplitude_Nm=.5)
    put(R/'wave.json',cfg,True)
    print(cfg,flush=True)
def smoke(task):
    row,ctl,c,limit=task
    r,t=sim(dict(row,**labels(c,ctl)),get(R/'wave.json'),limit,True)
    if ctl!=P:
        assert r['active_ok'] and r['hard'] and r['actual_slew']<=32.0001
        assert np.max(abs(t['motor']-t['cmd']))<1e-6
        if ctl in (F,Y):np.testing.assert_allclose(t['raw'][:,0],-t['raw'][:,1])
        if ctl==F:
            cfg=get(R/'wave.json')
            y=cfg['sign']*.5*np.sin(2*np.pi*(row['fraction']+np.arange(len(t['raw']))/50/cfg['period']))
            np.testing.assert_allclose(t['raw'][:,0]*4,y,atol=1e-11)
    else:assert r['motor']==0
    put(Q/('smoke-'+r['id']+'.json'),r)
    return r
def test():
    rows=[r for r in get(R/'sources.json') if r['split']=='train']
    row=next(r for r in rows if get(Q/(uid(dict(r,**labels('Normal',P)))+'.json'))['metrics']['completed'])
    jobs=[(row,ctl,c,1100) for ctl in ALL for c in CAP[:2]]
    with mp.Pool(N,init) as p:
        s=p.map(smoke,jobs,chunksize=1)
    for ctl in ALL:assert len({r['prefix'] for r in s if r['ctl']==ctl})==1
    assert len({r['prefix'] for r in s if r['ctl'] in ACT})==1
    assert all(r['seconds']>21 for r in s if r['ctl'] in ACT)
    put(R/'smoke.json',dict(count=len(s),ids=[v['id'] for v in s],verified=True,core=sha(SRC/'h2core.py'),
                              wave=sha(R/'wave.json'),identity=sha(R/'identity.json')))
    print('train smoke OK',row['index'],min(v['seconds'] for v in s),flush=True)
if __name__=='__main__':
    active()
    if sys.argv[1]=='check':check(sys.argv[2])
    if sys.argv[1]=='period':estimate()
    if sys.argv[1]=='test':test()

