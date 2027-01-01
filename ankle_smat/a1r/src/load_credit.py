"""Training-only assignment of bilateral exchange error to actions in the same episode."""
from host_gate import require_worker
require_worker()
from intervention import CycleLane,lowpass,events,P,HZ,target,np,bank
def transfer_values(curve,a,side,indices,period):
    # Phase zero is the ordinary confirmed onset. No alignment or time shift optimization.
    phi=100.*indices/period;other=(side+1)%2
    def at(j,signal,p):return np.interp(p,np.arange(101),curve[j,signal])
    front=(a[:,side]-at(side,3,phi))/P['tol'][3]
    rear=(a[:,other]-at(other,3,phi+50.))/P['tol'][3]
    knee=(a[:,side+2]-at(side,1,phi))/P['tol'][1]
    return np.column_stack([front,rear,knee])
def bilateral(trace,ends,bw,spec,ref):
    # Complete a transition before giving credit. The trailing foot uses the opposite half cycle as a training target.
    assert spec['split']=='train' and spec['mode']=='bare' and spec['trainable']=='human' and bw>0
    assert trace.shape==(len(ends),4) and np.isfinite(trace).all()
    credit=np.zeros(len(ends));stats=[]
    cutoff=np.r_[0,1+np.flatnonzero(ends),len(ends)]
    mix=np.array(spec['relative']);assert mix.shape==(3,) and np.all(mix>=0) and abs(mix.sum()-1.)<1.e-8
    horizon=spec['anticipation'];assert 2<=horizon<=11
    for a,b in zip(cutoff,cutoff[1:]):
        if b-a<28:continue
        z=trace[a:b];on,hits=events(z[:,:2])
        x=np.column_stack([lowpass(z[:,:2],15)/bw,lowpass(z[:,2:],6)])
        for side in (0,1):
            strikes=np.flatnonzero(hits[:,side])
            for k,u in enumerate(strikes):
                if u<max(10,horizon) or u+23>=len(x):continue
                history=u-strikes[k-1] if k else 0
                period=history if 38<=history<=85 else 120.*HZ/ref['scalars'][side,0]
                m=np.arange(min(13,int(round(.21*period))))
                d=transfer_values(ref['curves'],x[u+m],side,m,period)
                # Keep sensitivity beyond the saturated part of the inherited force penalty.
                e=np.hypot(1.,d/np.array([3.8,3.8,1.65]))-1.
                cost=e@mix
                # Smooth upper bound so an isolated impulse cannot overwhelm the fall penalty.
                gain=spec['weight']*(.52-2.4*np.tanh(cost/2.4))/HZ
                # Distributed over two command delays. Never crosses an episode boundary.
                for delay,amount in ((horizon,.35),(horizon//2,.45),(0,.2)):
                    credit[a+u+m-delay]+=amount*gain
                stats.append(dict(contact=int(a+u),side=side,period=float(period),peak=np.max(abs(d[:,:2]),0),rms=np.mean(d*d,0)**.5,
                          saturated=np.mean(np.hypot(1.,d[:,:2])>=6.,0),gain=float(gain.sum())))
    return credit,stats
def plan(j):
    items=[('paired',[.37,.37,.26],6,3.),('flexion',[.16,.14,.7],9,3.4),('rolloff',[.24,.58,.18],7,3.7),
           ('front',[.7,.2,.1],5,4.2),('gate',[.4,.32,.28],10,5.5),('coordinated',[.28,.34,.38],4,4.1)]
    kind,relative,delay,w=items[j%len(items)]
    return dict(name=kind,split='train',mode='bare',trainable='human',relative=relative,anticipation=delay,weight=w*(1.+.12*((j//6)%4)))
class TransferLane(CycleLane):
    def reward(self,integral):
        vec=super().reward(integral)
        from basis import vertical
        d=self.e.d
        self.contact_rows.append([*vertical(self.e.m,d,self.feet),*-np.degrees(d.qpos[[11,28]])])
        return vec
    def collect(self,job):
        c=job[1];assert self.e.bank is bank('train') and self.e.suit is None and c['mode']=='bare' and c['natural'] and not c['recover']
        self.contact_rows=[];data=super().collect(job)
        row=data[4];b,info=bilateral(np.array(self.contact_rows),row[:,2],self.e.mg,c['load_credit'],self.reference)
        row[:,1]+=b;data[5][-1]+=float(b.sum())
        # Summary in the local snapshot is ignored by actor, environment and resume state restoration.
        data[-1]['contact_credit']=dict(n=len(info),value=float(b.sum()),rms=np.mean([r['rms'] for r in info],0) if info else None)
        return data
def diagnostic(tag):
    from recovery_replay import H,Path,read,sha,put,replay,init_worker,concurrent,multiprocessing
    assert require_worker() in ('A','B')
    p=Path('servers',tag[6],'output/candidates',tag,'latest.npz');v=read('queue/stride.json')
    dest=Path('logs')/('credit-'+tag);dest.mkdir(exist_ok=True)
    from basis import make
    bw=make('bare','train').mg
    ids=v['normal'][:16]
    jobs=[(i,p,np.empty((0,26),'f'),500,dest) for i in ids]
    with concurrent.futures.ProcessPoolExecutor(5,mp_context=multiprocessing.get_context('fork'),initializer=init_worker) as pool:
        raw=list(pool.map(replay,jobs))
    records=[];regular=[]
    for r in raw:
        if not r['valid']:continue
        with np.load(dest/f"{r['index']:02}.npz") as f:
            assert r['archive']==sha(dest/f"{r['index']:02}.npz")
            x=np.c_[f['grf'],-np.degrees(f['qpos'][:,[11,28]])]
        b,a=bilateral(x,np.zeros(len(x)),bw,plan(0),target())
        # Raw force, causal onset, previous stride used by the actual learning code.
        _,hits=events(x[:,:2])
        sat=seen=0
        for s in [0,1]:
            for j,k in enumerate(np.flatnonzero(hits[:,s])):
                period=k-np.flatnonzero(hits[:,s])[j-1] if j else 0
                if not (38<=period<=85):continue
                z=x[k:k+8,s]/bw
                d=(z-target()['curves'][s,3,np.rint(100*np.arange(len(z))/period).astype(int)])/P['tol'][3]
                sat+=int((np.hypot(1.,d)>=6.).sum());seen+=len(z)
        regular.append([r['index'],sat,seen])
        for row in a:records.append(dict(row,start=r['index']))
    doc=dict(parent=sha(p),tag=tag,raw=raw,physical=sum(x['steps'] for x in raw),saturation=regular,contacts=records,
             platform=require_worker(),split='train',cost=sha('src/load_credit.py'),n=len(regular),events=len(records))
    put(dest/'diagnosis.json',doc);print(tag,len(regular),len(records),np.sum(regular,0)[1:],flush=True)
if __name__=='__main__':
    import sys
    for tag in sys.argv[1:]:diagnostic(tag)
