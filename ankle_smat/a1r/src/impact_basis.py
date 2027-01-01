"""Fit signed action changes from independently repeated, released training trials to a static actor."""
from host_gate import require_worker
require_worker()
from provenance import producer,evidence_digest
from grid_study import *
import native_control as nc
SOURCE=Path('queue/impact-source.json')
WINDOW=Path('queue/impact-records.npz')
def clean(t):
    assert t.shape==(546,129) and np.isfinite(t).all()
    # The last ten seconds are under unmodified feedback. Use both end points of that interval where available.
    z=t[46:];dt=z[-1,0]-z[0,0]
    assert abs(dt-9.98)<1.e-7
    hits=np.argwhere(events(z[:,1:3])[1])
    speed=(z[-1,3]-z[0,3])/dt
    return bool(.81<=speed<=.99 and abs(z[-1,5]-z[0,5])<=1. and len(hits)>=10 and np.all(np.diff(hits[:,1])!=0)
          and all(events(z[:,1:3])[1][j:j+250].any(axis=0).all() for j in range(251)))
def export():
    assert require_worker() in ('A','B')
    tag='cycle-A-00185'
    d=Path('logs','release-'+tag);r=read(d/'summary.json')
    path=Path('logs','native-'+tag)
    assert sha(path/'summary.json')==r['experiment'] and r['tag']==tag and r['split']=='train' and r['choice']>0
    assert r['source']==sha('src/impact_release.py') and r['actor']==sha(Path('servers/A/output/candidates',tag,'latest.npz'))
    base=read(path/'summary.json')
    assert base['repeat'] and base['source']==sha('src/native_control.py') and base['files']['checks.npz']==sha(path/'checks.npz')
    with np.load(path/'checks.npz') as z:
        coef=z['coef'][r['choice']]
        assert arr(coef)==r['target']
    dz=nc.wave(coef)
    traces={};kept=[];rows=[]
    for row in r['rows']:
        i=row['i'];side=row['side'];kind=row['tag']
        assert row['repeat'] and row['split']=='train' and i in read('queue/stride.json')['normal'][27:45]
        assert row['initial']==arr(bank('train')['state'][i])
        if not row['valid']:continue
        assert not row['first'] and row['min_gap']>=0. and abs(row['tail']-10.)<1.e-8
        f=d/kind/f'{i:02}.npz'
        assert sha(f)==row['archive']
        with np.load(f) as z:
            t=z['trace']
            assert arr(t)==row['trace'] and arr(z['end'])==row['end']
            if not clean(t):continue
            target=(dz if side==0 else dz.reshape(-1,2,13)[:,::-1].reshape(-1,26)) if kind=='change' else np.zeros_like(dz)
            np.testing.assert_array_equal(z['dz'],target)
            np.testing.assert_allclose(t[10:46,77:103],np.clip(t[10:46,103:].astype('f')+target[:36],-1.,1.),atol=1.e-7)
            np.testing.assert_array_equal(t[46:,77:103],t[46:,103:])
        traces[kind,i]=t
    for row in r['rows']:
        i=row['i']
        if row['tag']!='change' or ('base',i) not in traces or ('change',i) not in traces:continue
        x=traces['base',i];y=traces['change',i]
        np.testing.assert_array_equal(x[:11],y[:11])
        assert events(x[:,1:3])[1][27,row['side']]
        kept.append(dict(i=i,side=row['side'],reset=row['initial'],base=arr(x),change=arr(y),verified=True,min_gap=row['min_gap']))
        rows.append(np.stack([x[10:46,10:],y[10:46,10:]]))
    a=np.array(rows)
    assert len(kept)>=8 and len({r['i'] for r in kept})==len(kept)
    if not WINDOW.exists():compressed(WINDOW,records=a,dz=dz[:36])
    data=dict(tag=tag,actor=r['actor'],source=sha('src/impact_release.py'),experiment=sha(d/'summary.json'),basis=sha('src/impact_basis.py'),
        pulse=arr(dz[:36]),records=arr(a),raw=sha(WINDOW),split='train',records_ok=kept,mode='bare',ppo=False)
    if not SOURCE.exists():put(SOURCE,data)
    assert read(SOURCE)==data
    return data
def evidence():
    meta=read(SOURCE)
    assert meta['split']=='train' and not meta['ppo'] and meta['mode']=='bare' and meta['tag']=='cycle-A-00185'
    assert meta['basis']==evidence_digest('src/impact_basis.py',meta['basis'],'impact') and meta['source']==evidence_digest('src/impact_release.py',meta['source'],'impact') and meta['raw']==sha(WINDOW)
    records=meta['records_ok']
    assert len(records)>=8 and len({r['i'] for r in records})==len(records) and set(r['side'] for r in records)=={0,1}
    for item in records:
        i=item['i']
        assert i in read('queue/stride.json')['normal'][27:45] and item['reset']==arr(bank('train')['state'][i])
        assert item['verified'] and item['min_gap']>=0.
    with np.load(WINDOW) as z:
        a=z['records'];dz=z['dz']
        assert a.shape==(len(records),2,36,119) and arr(a)==meta['records'] and np.isfinite(a).all()
        assert dz.shape==(36,26) and arr(dz)==meta['pulse'] and abs(dz).max()<=1.65
    return a,dz,np.array([r['side'] for r in records])
def mask_by_phase():
    # Four overlapping intervals running from preparation to transfer of weight.
    t=np.arange(36)-17
    x=np.exp(-.5*((t[:,None]-[-10.,-3.,1.5,9.])/[3.8,2.33,2.42,4.7])**2)
    return x/x.sum(1)[:,None]
def labels(data,slide):
    indexes=np.arange(len(data['obs']))
    side=np.full(len(indexes),-1,int);offset=np.zeros(len(indexes),int)
    marks=np.argwhere(events(data['force'])[1])
    for k,j in marks:
        t=indexes-k-slide+17
        v=(0<=t)&(t<36)
        update=v&((side<0)|(abs(t-17)<abs(offset-17)))
        side[update]=j;offset[update]=t[update]
    use=indexes[(indexes>=62)&(indexes<len(indexes)-21)&(side>=0)]
    return use,side[use],offset[use]
def excitation(t,side,pulse):
    u=pulse[t].copy().reshape(len(t),2,13)
    left=side==1
    u[left]=u[left,::-1]
    return u.reshape(len(t),26)
def inverse(pre,u,scale):
    # Bound the preactivation update even when the parent is nearly fully saturated.
    a=np.tanh(pre)
    du=np.clip(a+scale*u,-.997,.997)
    z=np.arctanh(du)-np.clip(pre,-np.arctanh(.997),np.arctanh(.997))
    z+=np.where((np.sign(pre)*u<0.)&(abs(pre)>3.25),-np.sign(pre)*np.minimum(abs(pre)-3.25,scale*abs(u)*4.),0.)
    return np.clip(z,-2.8,2.8)
def project(w,seq,c):
    a,pulse,sides=evidence()
    assert 0<=c['observed']<=1. and .05<c['amplitude']<=1. and c['offset'] in (-1,0,1)
    fresh=[];keep=[]
    for d in seq:
        idx,leg,clock=labels(d,c['offset'])
        if len(idx)<50:continue
        fresh.append((d['obs'][idx],leg,clock))
        keep.append(d['obs'][:62])
    x,s,t=[np.concatenate(q) for q in zip(*fresh,strict=True)]
    extra=a[:,:,4:31,:67].reshape(-1,67)
    sx=np.repeat(sides,54);tx=np.tile(np.arange(4,31),len(a)*2)
    rate=c['observed']
    weights=np.r_[np.full(len(x),(1.-rate)/len(x)),np.full(len(extra),rate/len(extra))]
    X=np.vstack([x,extra]);s=np.r_[s,sx];t=np.r_[t,tx]
    early=np.vstack(keep)
    F=features_early(w,X);K=features_early(w,early)
    z=F@np.c_[w[4],w[5]].T
    pulse_at=excitation(t,s,pulse)
    delta=inverse(z,pulse_at,c['amplitude'])
    stages=mask_by_phase()[t]
    wanted=delta[:,None,:]*stages[:,:,None]
    cov=F.T@(F*weights[:,None])+c['guard']*K.T@K/len(K)+c['ridge_fit']*np.eye(129)
    B=np.linalg.solve(cov,F.T@(wanted.reshape(len(X),-1)*weights[:,None])).T.reshape(4,26,129)
    # Use the eight intervals and sides separately so that the early collision need not repeat a costly trailing movement.
    T=np.zeros((8,26,129))
    for side in (0,1):
        select=np.arange(26)//13==side
        for lead in (0,1):
            ok=lead==s
            L=np.linalg.solve(cov,F[ok].T@(wanted[ok][:,:,select].reshape(ok.sum(),-1)*weights[ok,None])).T.reshape(4,13,129)
            T[4*(side!=lead):4+4*(side!=lead),select]=L
    np.testing.assert_allclose(B.sum(0),T.sum(0),atol=1.e-8,rtol=1.e-7)
    act=np.tanh(z+F@T.sum(0).T)-np.tanh(z)
    desired_delta=np.clip(np.tanh(z)+pulse_at*c['amplitude'],-1.,1.)-np.tanh(z)
    rms=lambda v:np.sqrt(np.mean(v**2))
    gain=lambda p,q:np.sum(p*q)/max(1.e-9,np.sum(q*q))
    info=dict(observations=len(x),supplement=len(extra),clean=len(sides),preactivation=rms(delta),
             requested=rms(desired_delta),estimated=rms(act),projection=gain(act,desired_delta),
             early=rms(np.tanh(K@(np.c_[w[4],w[5]]+T.sum(0)).T)-np.tanh(K@np.c_[w[4],w[5]].T)))
    return T,info,np.vstack([x[::6],early[::4],extra[::3]])
if __name__=='__main__':
    meta=export()
    print('released pairs',len(evidence()[0]),[r['i'] for r in meta['records_ok']])
