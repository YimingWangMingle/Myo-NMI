"""Offline load transfer on ordinary training cases. No development initial states or reference shifts."""
from host_gate import require_worker
require_worker()
from wave_fit import *
from load_response import _original_sweep
from gait import lowpass
def cycle_signals(data,mg):
    f=np.asarray(data['force'])
    q=np.asarray(data['qpos'])[:,[6,11,12,23,28,29]].reshape(-1,2,3)
    h=np.asarray(data['heel']);v=np.gradient(h,axis=0)*HZ
    ctrl=.5+.5*np.array(data['action']).reshape(-1,2,13)
    touch,hit=events(f);waves=[];stats=[]
    for j in range(2):
        a=lowpass(np.degrees(q[:,j])*[1.,-1.,1.],6)
        same=lowpass(f[:,j],15)/mg
        other=lowpass(f[:,1-j],15)/mg
        stream=np.column_stack([a,same,other,h[:,j,2],v[:,j,2],ctrl[:,j],touch[:,j],touch[:,1-j]])
        ids=np.flatnonzero(hit[:,j])
        for aa,bb in zip(ids[:-1],ids[1:]):
            if aa<100:continue
            t=np.arange(aa,bb+1)
            waves.append([np.interp(np.linspace(aa,bb,101),t,x) for x in stream[t].T])
            stats.append([j,bb-aa,np.mean(touch[aa:bb,j]),np.mean(touch[aa:bb].all(1)),h[aa,j,0]-h[aa,1-j,0]])
    return np.array(waves),np.array(stats)
def check_profile(name,ids):
    p=Path('servers',name[6],'output/candidates',name,'latest.npz')
    assert require_worker() in ('A','B') and p.exists()
    spec=read(Path('servers',name[6],'queue/stride.json'))
    assert set(ids)<=set(spec['normal'])
    w=weights(p);x=[];metrics=[];rows=[]
    for i in ids:
        r,d=_original_sweep((i,640,w,True));rows.append(r)
        if not r['ok']:continue
        a,b=cycle_signals(d,sim().mg)
        if len(a):x.extend(a);metrics.extend(b)
    if not x:return
    x=np.array(x);stats=np.array(metrics);mu=x.mean(axis=0)
    ref=desired()['curves'].mean(0)
    dif=mu[:4]-ref
    gaps=[0,6,18,40,54,67,93,101]
    energy=np.stack([np.sum(dif[:,a:b]**2,axis=1) for a,b in zip(gaps,gaps[1:])])
    frac=energy/energy.sum(axis=0)
    f=Path('logs','transfer-'+name)
    compressed(f.with_suffix('.npz'),curves=x,scalar=stats)
    put(f.with_suffix('.json'),dict(policy=sha(p),archive=sha(f.with_suffix('.npz')),source=sha('src/support_profile.py'),condition='bare',split='train',
       rows=rows,complete=sum(int(r['ok']) for r in rows),cycles=len(x),nsub=sum(r['nsub'] for r in rows),mean=mu,gaps=gaps,shares=frac,scalars=stats.mean(0),platform=H))
    print(name,len(x),'period duty double length',np.round(stats[:,1:].mean(0),3),'force shares',np.round(frac[:,3],3),'knee shares',np.round(frac[:,1],2))
    for j in (1,3,4,6):print(j,np.round(mu[j,::5],2))
if __name__=='__main__':
    assert require_worker() in ('A','B')
    q=read('servers/A/queue/stride.json')
    sample=q['normal'][:5]
    for s in sys.argv[1:]:check_profile(s,sample)
