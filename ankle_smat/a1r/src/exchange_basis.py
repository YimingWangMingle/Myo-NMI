"""Construct human policy search directions from two-foot load-exchange measurements.
The short windows are not validated teachers. They do not enter BC, PPO batches or the evaluator.
"""
from host_gate import require_worker
require_worker()
from provenance import producer,evidence_digest
from paired_loading import *
from tone_study import features_early
import tone_study as tonic
def derive(tag):
    assert require_worker() in ('A','B') and tag.startswith('cycle-')
    src=Path('logs','exchange-'+tag)
    r=read(src.with_suffix('.json'))
    assert r['platform'] in ('A','B','Mac') and r['mode']=='bare' and r['scope']=='A1-R' and r['evidence_only'] and r['name']==tag
    assert r['actor']==sha(Path('servers',tag[6],'output/candidates',tag,'latest.npz'))
    assert r['split']=='train' and set(r['ids'])<=set(read('queue/stride.json')['normal']) and r['archive']==sha(src.with_suffix('.npz'))
    assert r['source']==evidence_digest('src/paired_loading.py',r['source'],'exchange') and all(q['split']=='train' for q in r['cases'])
    with np.load(src.with_suffix('.npz')) as z:
        response=z['measures']
        # Only directions reproduced in every available training window may seed the basis.
        viable=np.flatnonzero(np.isfinite(response).all((1,2)))
        assert 0 in viable and len(viable)>=2 and len(r['indices'])>r['optimization']
        i=int(min(viable,key=lambda j:r['forecast_loss'][j]))
        assert i>0
        np.testing.assert_array_equal(z['delta'][i],waveform(z['selected'][i]))
        result=dict(policy=r['actor'],source=r['source'],name=tag,prototype=z['selected'][i],selection=i,
            sha=r['archive'],indices=r['indices'],used=r['ids'],n_train=r['optimization'],platform=H,split=r['split'],evidence_only=True,
            scope=r['scope'],mode=r['mode'],definition=sha('src/exchange_basis.py'))
    return result
def export():
    assert require_worker() in ('A','B')
    folder=Path('queue','paired-loading.json')
    entries=[derive(k) for k in ['cycle-A-00121','cycle-B-00043']]
    if not folder.exists():put(folder,entries)
    d=witnesses()
    assert len(d)==len(entries)
    for v,u in zip(d,entries):
        np.testing.assert_array_equal(v['prototype'],u['prototype'])
        assert v['selection']==u['selection'] and v['sha']==u['sha']
        print(v['name'],v['selection'],len(v['indices']))
def witnesses():
    v=read('queue/paired-loading.json')
    assert len(v)==2 and {a['name'][6] for a in v}==set('AB')
    for r in v:
        assert r['scope']=='A1-R' and r['mode']=='bare' and r['platform'] in ('A','B','Mac') and r['split']=='train' and r['evidence_only'] is True
        assert r['selection']>0 and r['source']==evidence_digest('src/paired_loading.py',r['source'],'exchange') and r['definition']==evidence_digest('src/exchange_basis.py',r['definition'],'exchange')
        assert r['n_train']==6 and set(r['indices'])<=set(r['used'])<=set(read('queue/stride.json')['normal'])
        assert 8<len(r['indices'])<=len(r['used'])==16
        assert np.isfinite(waveform(np.asarray(r['prototype']))).all()
        if H==r['name'][6]:assert sha(OUT/'candidates'/r['name']/'latest.npz')==r['policy']
    return v
EXCHANGE=['lead_'+str(j) for j in range(8)]+['trail_'+str(j) for j in range(8)]+['unload','load','support','push','lift','stride','roll','drive','bias','offset','steer','speed']
def labels(w,p,X,c):
    samples=witnesses()
    z=features_early(w,X);u=(z[:,:128]@w[4].T+w[5]).reshape(-1,2,13)
    time0=(np.mod(p+.29,1.)-.29)*c['stretch']+c['shift']
    out=[]
    def convert(v):
        delta=np.clip(v,-1.4,1.4)
        dest=np.arctanh(np.clip(np.tanh(u)+delta,-.973,.973))
        q=np.where(delta>0,np.maximum(0.,dest-u),np.minimum(0.,dest-u))
        return np.clip(q,-4.5,4.5)*np.clip(abs(delta)/.06,0.,1.)
    signals=[]
    for q in samples:
        y=waveform(np.asarray(q['prototype']))
        signals.append([np.stack([np.interp(clock,np.arange(len(y))-OFFSET,x,left=0.,right=0.) for x in y[:,j].T],axis=2)
                        for j,clock in enumerate([time0,time0[:,::-1]])])
    # Decompose each direction by leg role and phase. Never add a phase input to the actor.
    for side in range(2):
        ticks=time0 if side==0 else time0[:,::-1]
        a,b=signals[0][side],signals[1][side]
        out.extend([convert(a),convert(b)])
        selected=signals[c['which']][side]
        for lo,hi in [(-14,-6),(-6,2),(2,11),(11,25)]:
            k=np.clip(np.minimum(ticks-lo+2,hi-ticks+2)*.25,0.,1.)
            out.append(convert(selected*k[:,:,None]))
        for group in [[2,3,6,7,8,9],[4,5,10,11,12]]:
            m=np.zeros_like(a);m[:,:,group]=selected[:,:,group]
            out.append(convert(m))
    for loc,width,change in [
        (.944,.057,{2:.58,3:.41,6:-.67,7:.68,8:-.34,9:-.49}),
        (.11,.12,{2:.44,3:.45,7:.68,8:-.55,9:-.64}),
        (.272,.101,{2:.68,3:.41,6:-.45,7:.8,8:-.87,9:-.91,10:.42,11:-.35}),
        (.438,.086,{11:.65,10:.54,12:-.57,5:.38,4:-.61}),
        (.581,.065,{11:-.39,12:.53,4:.55,10:-.3,7:.37}),
        (.725,.14,{7:.42,3:.47,8:-.54,2:.28,9:-.57}),
        (.983,.11,{12:-.81,4:-.62,10:.49,11:.4}),
        (.39,.12,{7:-.64,2:-.57,6:.45,9:.41})]:
        y=np.zeros_like(a);gate=ex.pulse(p,loc,width)
        for j,v in change.items():y[:,:,j]=gate*v
        out.append(convert(y))
    sign=np.array([1.,-1.])
    for gain in [np.ones_like(p),ex.pulse(p,.68,.24),np.clip(4.*X[:,65:66],-1.,1.),np.clip(2.5*X[:,66:67],-1.,1.)]:
        a=np.zeros_like(u);a[:,:,0]=gain*sign*.33;a[:,:,1]=-gain*sign*.31;out.append(a)
    assert len(out)==len(EXCHANGE)
    return np.stack(out,axis=1).reshape(len(X),-1)
def fit_exchange(w,c,seq):
    data=[];phase=[];start=[]
    for d in seq:
        p=cycles(d);idx=np.isfinite(p).all(1)
        if not np.any(idx):continue
        data.append(d['obs'][idx]);phase.append(p[idx]);start.append(d['obs'][:63])
    X=np.vstack(data);p=np.vstack(phase)
    a=features_early(w,X);prefix=features_early(w,np.vstack(start))
    y=labels(w,p,X,c)
    assert len(a)>=129
    reg=a.T@a/len(a)+np.eye(129)*.00016+c['regularization']*(prefix.T@prefix)/len(prefix)
    coeff=np.linalg.solve(reg,a.T@y/len(a))
    beta=coeff.T.reshape(len(EXCHANGE),26,129).copy()
    rms=np.sqrt(np.mean((a@coeff-y).reshape(len(a),len(EXCHANGE),26)**2,axis=(0,2)))
    assert np.isfinite(beta).all()
    return beta,dict(frames=len(X),shift=c['shift'],stretch=c['stretch'],rms=rms,labels=EXCHANGE,source=sha('queue/paired-loading.json'))
def direct():
    z=np.zeros((40,len(EXCHANGE)));k=1
    for j in range(2):
        for first,second in [(1.,1.),(1.,0.),(0.,1.),(1.,.51),(.51,1.)]:
            for step in [.27,.53,.9]:
                z[k,[j,j+8]]=np.array([first,second])*step;k+=1
    for j,indices in enumerate([[3,4,11,12],[3,4,5],[6,7,14,15],[3,11],[3,4,11,18],[16,17,18],[16,18,19],[17,18,19,22],[16,17,18,19,21,22]]):
        z[k+j,indices]=.53
    return z
def test_projection(tag):
    assert require_worker() in ('A','B');v=read('queue/stride.json')
    path=Path('servers',tag[6],'output/candidates',tag,'latest.npz');w=weights(path)
    ids=v['normal'][16:26];hold=v['normal'][26:30];x=direct()
    c=dict(regularization=.15,stretch=56.,shift=0.,which=int(tag[6]=='B'))
    with concurrent.futures.ProcessPoolExecutor(5,mp_context=multiprocessing.get_context('fork'),initializer=init_worker) as pool:
        source=list(pool.map(serialize_sweep,[(i,350,w,True) for i in ids]))
        beta,report=fit_exchange(w,c,[t for r,t in source if r['ok']])
        d=list(pool.map(checked_packet,[(i,295,stance.net(w,beta,a)) for a in x for i in hold]))
    assert not set(hold)&set(ids+v['normal'][:16])
    f=Path('logs','projected-'+tag)
    compressed(f.with_suffix('.npz'),basis=beta,coeff=x)
    put(f.with_suffix('.json'),dict(platform=H,scope='A1-R',mode='bare',split='train',policy=sha(path),source=sha('src/exchange_basis.py'),
      archive=sha(f.with_suffix('.npz')),fit=ids,test=hold,stats=report,rows=[r for r,t in d],physical=sum(r['nsub'] for r,t in d+source)))
    values=[]
    for j in range(len(x)):
        pairs=[r for r,t in d[4*j:4*j+4] if r['ok']]
        if len(pairs)<4:continue
        values.append([j,*np.mean([[r['err'][3],r['err'][1],r['speed'],abs(r['drift']),r['repeated']] for r in pairs],0)])
    print(tag,len(values),np.round(sorted(values,key=lambda k:k[1]+.04*k[2]+.6*abs(k[3]-.9))[:4],3))
if __name__=='__main__':
    export()
    for t in sys.argv[1:]:test_projection(t)
