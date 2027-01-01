"""Single writer tasks. Partial files are invisible to consumers, failed tasks retained."""
from host_gate import require_worker
require_worker()
from basis import *
import socket,fcntl,threading,multiprocessing,concurrent.futures,traceback,subprocess,signal,collections
from replay import simulate
HOST=H
OUT=ROOT/'output';LOG=ROOT/'logs';Q=ROOT/'queue';WORK=ROOT/'work'
for p in (OUT,LOG,Q,WORK):p.mkdir(exist_ok=True)
def check(stop_margin=300):
    if H in ('A','B'):
        assert (ROOT/'../../ankle_smat/ankle-v1.1/STOP').exists()
        lease(stop_margin)
    if (ROOT/'STOP').exists() or (ROOT/'STOPPED_AFTER_A1R').exists():raise InterruptedError('stopped')
def write_log(p,x):
    with open(p,'a') as f:f.write(json.dumps(x,ensure_ascii=False,allow_nan=False)+'\n')
def inventory():
    digest=valid();an,demo,ex=load()
    t=read('runtime/14/kit/exosuit.json')['tunable']
    assert t['kb']['value']==2 and t['damping_Ns_m']['value']==20 and set(t['initial_slack_mm']['value'].values())=={10}
    allow('R0_baseline')
    for arg in [('A2',),('R1_recovery','device'),('R4_passive','human','active')]:
        try:allow(*arg)
        except ValueError:continue
        raise AssertionError('admission')
    w=weights(T/'latest.npz');x=np.array(demo.IDENTITY['human_in'],np.float32)
    result={'inputs':digest,'fixed':arr(demo.actor(w,x)),'raw':arr(x),'stack':[sys.version.split()[0],np.__version__,mj.__version__],'models':{}}
    a=make('bare','train');b=make('mass','train');c=make('passive','train')
    assert abs(b.m.body_mass.sum()-a.m.body_mass.sum()-1.04)<1e-10
    assert np.array_equal(b.m.body_mass,c.m.body_mass) and np.array_equal(b.m.body_inertia,c.m.body_inertia)
    assert set(bank('train')['source']).isdisjoint(bank('dev')['source'])
    for cid in C:
        r=simulate(cid,0,seconds=.5)
        result['models'][cid]=dict(model=r['model'],q=r['q_hash'],v=r['v_hash'],action=r['action_hash'])
    if H in ('A','B'):
        import torch as th
        th.set_num_threads(1);assert th.__version__==LOCKED['environment']['torch']
        saved=th.load(T/'latest.pt',map_location='cpu',weights_only=False)
        for a,b in zip(w,saved['actor'].values(),strict=True):np.testing.assert_array_equal(a,b.numpy())
        assert saved['step']==12210176 and saved['pi_opt']['state'] and saved['vf_opt']['state'] and saved['config']==read(T/'config.json')
        result.update(optimizer='Adam, actor + critic restored',torch=th.__version__,normalization=saved['normalization'],std=arr(saved['std'].numpy()))
        assert sha('runtime/ppo_original.py')==L['files']['runtime/ppo_original.py']
        cfg=dict(host=H,result=result,capacity=capacity(),pressure=pressure(),disk=shutil.disk_usage('.').free,path=ex.__file__,remaining=lease(),cwd=str(ROOT),time=time.time())
        put(LOG/'preflight.json',cfg)
        print(H,hashlib.sha256(jsonstr(result).encode()).hexdigest(),cfg['capacity']['workers'],cfg['disk']//2**30)
def roster():
    assert H=='A'
    d=read('inputs/controls.json')
    work={h:[] for h in 'AB'}
    for cid in (5,2,3):
        for i in range(24):
            h=d[f'{cid}-{i}']['host']
            work[h].append([cid,i])
    assert sum(map(len,work.values()))==72
    put(Q/'R0.json',dict(issuer='A',inputs=sha('inputs.lock.json'),work=work,stage='R0_baseline',admitted=time.time(),until=read('inputs/lease.json')['stop']))
def measure():
    hz=os.sysconf('SC_CLK_TCK');g=os.getpgrp();cpu=rss=0
    for p in Path('/proc').glob('[0-9]*/stat'):
        try:
            a=p.read_text().rsplit(')',1)[1].split()
            if int(a[2])!=g:continue
            cpu+=sum(int(a[j]) for j in (11,12,13,14))/hz
            rss+=int(a[21])*os.sysconf('SC_PAGE_SIZE')
        except (OSError,IndexError,ValueError):pass
    return cpu,rss
class Meter:
    def __init__(self,stage):
        self.stage=stage;self.cap=capacity();self.workers=self.cap['workers'];self.j=0;self.units=0;self.windows=[];self.live={};self.t=time.monotonic();self.cpu=measure()[0];self.u=0
    def record(self,why='',force=False):
        t=time.monotonic();dt=t-self.t
        if dt<60 and not force:return
        cpu,rss=measure()
        n=self.units
        for f in list(self.live):
            try:n+=int(read(f)['steps'])
            except (FileNotFoundError,KeyError):pass
        v=(cpu-self.cpu)/dt/self.cap['capacity'];self.windows.append(v)
        data=dict(t=time.time(),stage=self.stage,seconds=dt,slots=len(self.live),project_cpu=v,steps=n,steps_s=(n-self.u)/dt,rss_MiB=rss/2**20,**self.cap,**pressure(),reason=why)
        if len(self.windows)>=2 and max(self.windows[-2:])<.95:data.update(rebalance=True)
        write_log(LOG/'cpu.jsonl',data);put(LOG/'meter.json',data)
        self.t=t;self.cpu=cpu;self.u=n
def task(t):
    check()
    tag,cid,i,model,seconds,split=t
    root=OUT/tag;root.mkdir(parents=True,exist_ok=True)
    base=f'{cid}-{i:02}';p=root/(base+'.npz');q=p.with_suffix('.json');beat=q.with_suffix('.pulse')
    start=time.time()
    with lock(WORK/(tag.replace('/','_')+'-'+base+'.lock')):
        if q.exists():
            r=read(q)
            assert r['archive']==sha(p) and r['policy']==sha(model) and r['index']==i and r['cid']==cid and r['split']==split and r['limit']==seconds
            return r['ticks'],0.
        def heart(elapsed):
            check(120)
            put(beat,dict(host=H,pid=os.getpid(),start=start,steps=round(elapsed*50),lease=time.time()+180,updated=time.time()))
        heart(0)
        try:
            r=simulate(cid,i,p,seconds,heart,model,split)
            r.update(limit=seconds,wall=time.time()-start,ended=time.time(),start=start)
            if tag=='R0_baseline':
                prior=read('inputs/controls.json')[f'{cid}-{i}']
                delta=[k for k,v in prior.items() if k!='gait' and r[k]!=v]
                if prior['gait'] is not None and (not r['gait'] or not np.array_equal(prior['gait']['worst'],r['gait']['worst'])):delta.append('gait')
                r.update(disagreement=delta)
            put(q,r)
            return r['ticks'],r['wall']
        except BaseException:
            put(root/(base+'.failure'),traceback.format_exc());raise
def pool(tasks,stage,workers=None,meter=None):
    mt=meter or Meter(stage);n=workers or mt.workers
    pending=collections.deque(tasks);done=0;running={};last=time.monotonic();cap=min(n,mt.workers);t0=last
    with concurrent.futures.ProcessPoolExecutor(n,mp_context=multiprocessing.get_context('fork')) as ex:
        while pending or running:
            check()
            if pressure()['free_MiB']<1600:cap=max(1,cap-1)
            elif len(mt.windows)>=2 and max(mt.windows[-2:])<.95:cap=min(n,cap+1)
            while pending and len(running)<cap:
                t=pending.popleft();pulse=OUT/t[0]/f'{t[1]}-{t[2]:02}.pulse'
                mt.live[pulse]=time.time();running[ex.submit(task,t)]=pulse
            finished,_=concurrent.futures.wait(running,timeout=2,return_when=concurrent.futures.FIRST_COMPLETED)
            for f in finished:
                path=running.pop(f);mt.live.pop(path)
                steps,wall=f.result();done+=1
                if wall:mt.units+=steps
            if time.monotonic()-last>=5 or finished:
                put(LOG/'state.json',dict(stage=stage,host=H,time=time.time(),lease=time.time()+180,finished=done,available=cap,active=len(running),queued=len(pending),elapsed=time.monotonic()-t0,steps=mt.units))
                last=time.monotonic()
            mt.record('all remaining independent starts dispatched' if not pending else 'saturated task queue')
    if not meter:mt.record('stage boundary or long final episode',True)
def r0():
    with lock(WORK/'R0.lock'):
        check();j=read(Q/'R0.json')
        assert j['issuer']=='A' and j['inputs']==valid() and j['until']>time.time() and j['stage']=='R0_baseline'
        stage=j['stage']
        assert read(LOG/'preflight.json')['result']['inputs']==j['inputs']
        ts=[(stage,c,i,T/'latest.npz',90,'dev') for c,i in j['work'][H]]
        pool(ts,stage)
        root=OUT/stage
        dif={p.name:read(p)['disagreement'] for p in root.glob('*.json') if read(p)['disagreement']}
        put(LOG/'r0.json',dict(at=time.time(),n=len(ts),diff=dif,inputs=valid(),host=H))
        assert not dif,dif
if __name__=='__main__':
    {'inspect':inventory,'roster':roster,'R0':r0}[sys.argv[1]]()
