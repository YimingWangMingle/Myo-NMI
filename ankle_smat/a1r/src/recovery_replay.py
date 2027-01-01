"""Re-test old training residuals on the current bare policy. Only reproducible, legal training continuations can supervise."""
from host_gate import require_worker
require_worker()
from consistent_study import *
import recovery
def library(root,i):
    p=Path(root)/'teachers'/f'{i:02}.npz'
    v=read('queue/stride.json')
    assert i in v['hard'] and root.name=='R1_rolling'
    r=read(p.with_suffix('.json'));a=read(root/'summary.json')
    assert i in a['difficult'] and r['index']==i and r['valid'] and not r['fall'] and r['first'] is None
    assert r['mode']=='bare' and r['split']=='train' and r['archive']==sha(p) and r['state']==arr(bank('train')['state'][i])
    n=r['frames'];assert 0<n<250
    with np.load(p) as z:
        assert len(z['obs'])==500
        # Only copy the residual actually used, including clipping. No controller is present during evaluation.
        y=(z['action'][:n]-z['baseline'][:n]).astype('f')
        assert y.shape==(n,26) and np.isfinite(y).all()
        assert np.max(abs(y))<=2.0000001
    return y
def replay(job):
    i,path,delta,tail,save=job
    assert i in read('queue/stride.json')['legal']
    assert 0<=len(delta)<250 and delta.shape[1:]==(26,) and np.isfinite(delta).all()
    e=sim();restore(e,i);m,d=e.m,e.d;net=load()[1].actor
    assert e.bank is bank('train') and e.suit is None and clear(d.qpos)>=-1.e-8 and d.time==0.
    feet=foot_ids(m);w=policy_at(path);prof=[];first=None;gap=clear(d.qpos);flight=maxflight=0;contact=0;loss=0;obs0=[];actions=[];base=[];joint=[];force=[]
    old=np.stack([d.site(s+'_heel_btm').xpos.copy() for s in 'rl'])
    for k in range(tail):
        o=obs(e);a=net(w,o)
        u=np.clip(a+delta[k].astype(a.dtype),-1.,1.) if k<len(delta) else a
        if save:
            obs0.append(o);actions.append(u);base.append(a);joint.append(d.qpos.copy());force.append(vertical(m,d,feet))
        checked_step(e,u);gap=min(e.min_gap,gap)
        if save:prof.append(e.min_gap)
        if gap< -1.e-8 and first is None:first=k
        on=vertical(m,d,feet)>=20;flight=0 if on.any() else flight+1;maxflight=max(maxflight,flight);contact+=int(on.any())
        cur=np.stack([d.site(s+'_heel_btm').xpos.copy() for s in 'rl'])
        slip=np.minimum(1.,np.linalg.norm(cur[:,:2]-old[:,:2],axis=1)*HZ)@on.astype(float);old=cur
        loss+=float(.07*slip+.5*np.mean((a-u)**2)+1.6*(e.prev_y-e.y0)**2+.2*min(e.vy**2,1.)+
           .13*min(4.,(d.qvel[e.x]-.9)**2)+12.*max(0.,.856-d.qpos[e.height])**2+70.*max(0.,.018-e.min_gap)**2)
        if e.fell:break
    speed=(d.qpos[e.x]-e.x0)/d.time;dr=e.prev_y-e.y0
    value=loss/e.tick+1.8*dr**2+3.4*(speed-.9)**2+.29*e.vy**2+8.*max(0.,.864-d.qpos[e.height])**2+2.*max(0,maxflight-2)+8.*(1-contact/e.tick)
    if first is not None:value+=98.+80*max(0.,-gap)+23*(1-first/tail)
    if e.fell:value+=205.+207.*(1-e.tick/tail)
    ok=bool(tail==500 and e.tick==tail and not e.fell and first is None and maxflight<=5 and abs(dr)<=1. and .65<=speed<=1.2)
    result=dict(index=i,mode='bare',split='train',loss=float(value),first=first,fall=bool(e.fell),margin=float(gap),ticks=e.tick,steps=round(d.time/DT),
      contact=contact,maxflight=maxflight,dy=float(dr),speed=float(speed),valid=ok,frames=len(delta),handoff_s=len(delta)/HZ,state=arr(bank('train')['state'][i]))
    if save:
        dest=Path(save)/f'{i:02}.npz'
        compressed(dest,obs=np.array(obs0),action=np.array(actions),baseline=np.array(base),qpos=np.array(joint),grf=np.array(force),margin=np.array(prof),residual=delta)
        result.update(policy=sha(path),archive=sha(dest),control=arr(np.array(actions)))
        put(dest.with_suffix('.json'),result)
    return result
def probe_recovery(tag):
    assert require_worker() in ('A','B')
    v=read('queue/stride.json')
    root=Path('servers/A/output/R1_rolling')
    p=Path('servers',tag[6],'output/candidates',tag,'latest.npz')
    jobs=[(i,p,x,500,None) for i in v['hard'] for x in [np.zeros((0,26),'f'),library(root,i)]]
    with concurrent.futures.ProcessPoolExecutor(5,mp_context=multiprocessing.get_context('fork'),initializer=init_worker) as pool:
        out=list(pool.map(replay,jobs))
    put('logs/refresh-'+tag+'.json',dict(policy=sha(p),hard=v['hard'],source=sha('src/recovery_replay.py'),prior=sha(root/'summary.json'),
        scope='A1-R',split='train',platform=H,mode='bare',physical=sum(x['steps'] for x in out),records=out))
    for k in [0,1]:
        rows=out[k::2];print(tag,k,sum(r['valid'] for r in rows),sum(r['first'] is not None for r in rows),[(r['index'],r['ticks']) for r in rows if not r['valid']],flush=True)
if __name__=='__main__':
    for tag in sys.argv[1:]:probe_recovery(tag)
