"""Training ablation. Retain the same four-contact residual and update its clock only after actual past events."""
from host_gate import require_worker
require_worker()
from heel_clock import *
from trials import S as STRICT
from landing import rewind
from sequence_probe import step_trial

class Phase:
    def __init__(self,d,gain):
        assert gain in (0.,.5,1.)
        self.state=None;self.count=np.zeros(2,int)
        self.gain=gain;self.period=d['period'];self.last=d['contact']-d['tick']
        self.previous=d['side'];self.index=0;self.offset=0.;self.goal=0.;self.events=[];self.trace=[]
        self.required=round(HZ*STRICT['debounce_s'])
        assert self.last==-round(.24*self.period)
    def sample(self,t,f):
        assert len(self.trace)==t and np.shape(f)==(2,) and np.isfinite(f).all()
        # Apply only corrections computed from earlier control ticks.
        self.offset+=float(np.clip(self.goal-self.offset,-.55,.55))
        self.trace.append(self.offset)
        row=f>=STRICT['contact_N'];hit=np.zeros(2,bool)
        if self.state is None:self.state=row.copy()
        else:
            self.count=np.where(row!=self.state,self.count+1,0)
            changed=self.count>=self.required
            hit=changed&row
            self.state[changed]=row[changed]
            self.count[changed]=0
        for j in np.flatnonzero(hit):
            self.events.append((t,int(j)))
            if j==self.previous:continue
            self.index+=1;self.previous=j
            lateness=t-(self.last+self.index*.5*self.period)
            self.goal=self.gain*float(np.clip(lateness,-.18*self.period,.18*self.period))
        return (t-self.last-self.offset)/self.period

def action(d,z,f,t,n):
    def side(k):
        a=((f+.5*k)*K)%K;left=int(a);part=a-left
        return ((1.-part)*z[left%K]+part*z[(left+1)%K])*min(1.,(t+1)/5.,(n-t)/7.)
    return np.concatenate([side(d['side']),side(1-d['side'])]).astype('f')

def assess(d,path,z,gain):
    admit();w,actor=policy_seq(path)
    assert d['source']==actor and d['split']=='train' and d['state']==arr(bank('train')['state'][d['i']])
    e=sim();rewind(e,d['fragment'])
    assert e.tick==d['tick'] and e.bank is bank('train') and e.suit is None and not e.other_forces.any()
    net=load()[1].actor;feet=foot_ids(e.m);p=Phase(d,gain)
    n=round(d['period']*2.08);v=[];record=[];gap=d['clearance']
    x0=e.d.qpos[e.x];y0=e.prev_y
    for t in range(n+500):
        state=points(e,feet);record.append(state)
        pi=net(w,obs(e))
        if t<n:
            phase=p.sample(t,state[:2]);u=action(d,z,phase,t,n);v.append(u)
            pi=np.clip(pi+u,-1.,1.)
        checked_step(e,pi);gap=min(gap,e.min_gap)
        if gap< -1.e-8 or e.fell:break
    x=np.asarray(record);ticks=e.tick-d['tick']
    assert len(x)==ticks and round(e.d.time/DT)==24*e.tick
    hits=events(x[:n,:2])[1]
    assert np.array_equal(np.argwhere(hits),np.array(p.events,int).reshape(-1,2))
    ok=bool(gap>=-1.e-8 and not e.fell and ticks==n+500)
    r=dict(i=d['i'],ok=ok,v=(e.d.qpos[e.x]-x0)*HZ/ticks,drift=e.prev_y-y0,nsub=ticks*24,BW_N=e.mg,size=n,
        split='train',mode='bare',gap=gap,fall=e.fell)
    window=trace_features(x[:n],d['period'],r) if ticks>=n else dict(ok=False)
    clean=False;vel=drift=None;tail=x[n:]
    if ok:
        vel=(tail[-1,8]-tail[0,8])*HZ/499.
        drift=tail[-1,10]-tail[0,10]
        recent=events(tail[:,:2])[1];h=np.argwhere(recent)
        clean=bool(.81<=vel<=.99 and abs(drift)<=1. and len(h)>=10 and np.all(np.diff(h[:,1])!=0)
                   and all(recent[j:j+250].any(0).all() for j in range(251)))
    return dict(r,metrics=window,safe_after=clean,speed_after=vel,drift_after=drift,release=len(tail),
                trajectory=arr(x),gain=gain,events=p.events),dict(x=x,delta=np.asarray(v),feedback=np.asarray(p.trace))

def sample_case(d,path,z,folder,gain):
    f=folder/f"{d['i']:02}-{int(gain*10):02}.npz";desc=f.with_suffix('.json')
    tick=sha(folder/'protocol.json')
    if desc.exists():
        t=read(desc)
        assert t['setup']==tick and t['state']==state_sig(d) and sha(f)==t['raw']
        return t
    r,x=assess(d,path,z,gain)
    # Independent replay of the recorded intervention on one start checks the online and file-backed paths.
    checks=0
    if d['i']==read(folder/'protocol.json')['source_i'] and len(x['delta'])==r['size']:
        t,y=step_trial((d,path,x['delta'],500,None))
        assert t['nsub']==r['nsub'] and arr(y)==r['trajectory']
        checks=t['nsub']
    compressed(f,**x)
    put(desc,dict(r,state=state_sig(d),setup=tick,raw=sha(f),extra_check=checks))
    return read(desc)

def run(tag):
    admit();assert tag in STAGES
    path=prepare(tag);p=Path('logs','repeat-'+tag);base=read(p/'summary.json')
    clock=Path('logs','clock-'+tag+'.json');old=read(clock)
    assert old['parent']==sha(p/'summary.json') and old['code']==sha('src/heel_clock.py')
    assert base['parent']==sha(path) and base['split']=='train' and base['source']==sha('src/repeated_exchange.py')
    dest=Path('logs','clock-response-'+tag);dest.mkdir(exist_ok=True)
    if (dest/'summary.json').exists():
        print(tag,'verified',read(dest/'summary.json')['physical']);return
    ids=[y['i'] for y in base['checks']]
    protocol=dict(code=sha(__file__),clock=sha(clock),model=sha(path),source=sha(p/'summary.json'),split='train',
         inputs=valid(),settings=sha('protocol.yaml'),training=ids,source_i=ids[0],gains=[.5,1.],control='saved fixed periods')
    if not (dest/'protocol.json').is_file():put(dest/'protocol.json',protocol)
    assert read(dest/'protocol.json')==protocol
    spent=0;trials=[]
    with np.load(p/'epoch-055.npz') as f:coef=f['center']
    assert arr(coef)==base['coeff']
    for source in base['checks']:
        admit();i=source['i']
        if not source['available']:continue
        d=ready(i,path);spent+=d['nsub']
        assert d['ready'] and source['reset']==d['state']
        f=p/('release-%02d'%i)/'applied.npz'
        assert source['measures'][1]['trace']==sha(f)
        with np.load(f) as z:
            act=schedule(d,coef)
            np.testing.assert_array_equal(z['delta'],act)
            control=Phase(d,0.)
            if len(z['x'])>=len(act):
                params=np.stack([action(d,coef,control.sample(t,row[:2]),t,len(act)) for t,row in enumerate(z['x'][:len(act)])])
                np.testing.assert_array_equal(act,params)
        responses=[sample_case(d,path,coef,dest,g) for g in protocol['gains']]
        spent+=sum(r['nsub']+r['extra_check'] for r in responses)
        measured=next(y for y in old['plans'] if y['i']==i)['applied']
        before=source['measures'][1]
        trials.append(dict(i=i,control=measured,clean=before['clean'],responses=responses))
        put(dest/'progress.json',dict(cases=len(trials),steps=spent,at=time.time()))
        print(tag,i,[round(m['vertical'],4) if m['ok'] else None for m in [measured]+[r['metrics'] for r in responses]],
              [before['clean']]+[r['safe_after'] for r in responses],flush=True)
    put(dest/'summary.json',dict(host=H,tag=tag,protocol=protocol,rows=trials,physical=spent,split='train',ppo=False,teacher=False))
    print(tag,'done',spent,flush=True)
if __name__=='__main__':
    with lock('work/clock-response.lock'):run(sys.argv[1])
