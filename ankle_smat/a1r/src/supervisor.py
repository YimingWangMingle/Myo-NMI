"""A1-R lifecycle with immutable dispatch contract, single writer per host and recovery at rollout boundaries."""
from host_gate import require_worker
require_worker()
from cycle import registry,proof,status
from intervention import *
from landing import landing
from local import running
from tasks import measure,threading,write_log
import fcntl,traceback,shlex
def signature_set():
    return {p.name:sha(p) for p in sorted(Path('src').glob('*.py')) if p.name in ('supervisor.py','landing.py','intervention.py','block.py','runner.py','selector.py','ppo.py','basis.py','adapt.py','replay.py','judge.py','local.py','cycle.py','tasks.py','diagnose.py','recovery.py')}
def grant():
    assert H=='A' and read(Q/'campaign.json')['lock']==valid()
    put(Q/'service.json',dict(issuer='A',scope='A1-R',stop_after='A1-R',until=read('inputs/lease.json')['stop'],created=time.time(),lock=valid(),
        source=signature_set(),roles={'A':'recovery plus cycle reward','B':'landing mechanics plus cycle reward'},trainable=['human'],admission=['bare'],after_bare='requires complete signed-off frozen re-evaluation on all 24 starts',
        no_auto_stage=True,lease_s=3600,seed=P['seed'],job=read(Q/'first.json')))
def permit():
    v=read(Q/'service.json')
    assert v['issuer']=='A' and H in v['roles'] and v['scope']==v['stop_after']=='A1-R' and v['admission']==['bare']
    assert v['until']==read('inputs/lease.json')['stop'] and v['trainable']==['human'] and v['source']==signature_set()
    assert v['lock']==valid();check()
    return v
def consume():
    hz=capacity()['capacity'];cpu=measure()[0];t0=time.monotonic();last=0
    while True:
        time.sleep(15)
        if (ROOT/'STOP').exists():return
        now=time.monotonic();dt=now-t0
        try:
            job=read(LOG/'training.json') if (LOG/'training.json').exists() else {}
            pulse=dict(host=H,time=time.time(),expires=time.time()+180,job=job.get('candidate'),step=job.get('steps'),worker=os.getpid())
            put(LOG/'heartbeat.json',pulse)
            if dt>=60:
                c,mem=measure()
                total=sum(read(p)['trained']['actual'] for p in (OUT/'registry').glob('*.json'))
                if job and not (OUT/'registry'/(job['candidate']+'.json')).exists():total+=job['steps']
                r=dict(**pulse,seconds=dt,active_cpus=hz,utilization=(c-cpu)/dt/hz,rss_MiB=mem/2**20,steps=total,ppo_steps_s=max(0,total-last)/dt if last else None,**pressure())
                write_log(LOG/'service-cpu.jsonl',r)
                last=total;t0=now;cpu=c
        except Exception as e:put(LOG/'meter-fault.txt',repr(e))
def leader(rows):
    x=choose(rows);put(OUT/'leaders.json',x)
    return x
def stable_score(r):
    v=vector(r)
    return v[0]*5+v[1]*3+v[2]+v[3]+v[4]*.5
def analysis(rows,step):
    front=leader(rows);idx={r['candidate']:r for r in rows}
    # Keep a separate contact-error line to avoid eliminating useful gait candidates at first setback.
    n=0;best=1e9
    for r in rows:
        if key(r)<best-1e-5:best=key(r);n=0
        else:n+=1
    names=['balanced','humanlike','safest','stable']
    pick='balanced' if n>=3 or step%3==0 else names[(step+int(H=='B'))%4]
    base=idx[front[pick]]
    if H=='B' and step%4==1:
        base=min(rows,key=lambda r:deviations(r['score']))
    if n>=3 and n%3==0:base=idx[front['balanced']]
    old=OUT/'candidates'/base['candidate']
    s=base['score'];diag=classify(base)
    failures=inspect_failures(old/'full',2)
    if n>=3 and n%3==0:
        score=evaluate(old/'full',2,old/'latest.npz')
        assert score['strict']==s['strict'] and score['hard']==s['hard']
        put(OUT/'rollback'/f'review-{H}-{step:05}.json',dict(from_model=rows[-1]['candidate'],to=base['candidate'],failures=failures,criteria=diag,source=signature_set(),stall=n))
    return base,front,n,diag
def recipe(ticket,step,rows):
    selected,front,stall,d=analysis(rows,step)
    old=OUT/'candidates'/selected['candidate']
    parent=old/'latest.pt';prior=read(old/'config.json')
    prev=prior.get('intervention',{})
    extra=dict(cycle=prev.get('cycle',0.),pre=prev.get('pre',0.))
    seed=ticket['seed']+100000+2*step+int(H=='B')
    def choice(vals):return vals[(step//3+stall+int(H=='B'))%len(vals)]
    kwargs={k:prior[k] for k in ['lr_h','kl_stop','mix','reward','onset_weight','aux','bc_steps','keep','bc_lr','rom','speed','fall','lateral_velocity']}
    arm='gait';teacher=None
    landing_ok=H=='B' and (OUT/'R2_landing/summary.json').exists() and bool(read(OUT/'R2_landing/summary.json')['accepted'])
    trial=(step-1)%8
    if H=='A' and trial in (1,4) and (d['hard'] or d['early']):
        teacher=OUT/('R1_transfer' if trial==1 else 'R1_search');arm='joint'
        kwargs.update(bc_steps=choice([24,48,96]),bc_lr=3.0e-5,keep=choice([2.,4.,8.]),aux=1.8)
        change='recovery_retention';why='transfer only reproducible recovery actions with stronger ordinary-state retention'
    elif landing_ok and trial in (0,3,6):
        teacher=OUT/'R2_landing';arm='joint'
        kwargs.update(bc_steps=choice([96,192,320]),bc_lr=choice([4.e-5,7.e-5,1.1e-4]),keep=choice([.8,1.5,2.]),aux=choice([1.,3.,5.]))
        change='physical_landing_BC';why='fit simulated braking actions from training-only rollouts with lower force and knee RMSE'
    elif trial in (0,3,6):
        extra['cycle']=choice([1.,2.,.65,3.2,1.4,4.])
        change='full_stride_credit';why='reward aligned complete cycles, including credit to actions before strike'
    elif trial in (2,5):
        extra['pre']=choice([.5,1.,2.,3.,4.,.25])
        change='precontact_compliance';why='test less abrupt heel descent and more knee flexion at load acceptance'
    elif trial==7 and (d['errors']['speed'] or d['errors']['alternating']):
        w=list(kwargs['reward']['weights']);w[3 if d['errors']['speed']>d['errors']['alternating'] else 8]=choice([2.,4.,6.])
        kwargs['reward']=dict(kwargs['reward'],weights=w);change='rhythm_guard';why='control repeated strikes while holding the speed criterion'
    else:
        kwargs.update(lr_h=choice([1.5e-6,3.e-6,6.e-6,8.e-6]),kl_stop=choice([.008,.012,.015]))
        change='conservative_optimization';why='check measured update size against retention of a stable gait'
    c=proposal('R1_recovery' if H=='A' else 'R2_gait','bare',arm,seed,parent,ticket['job']['legal'],ticket['job']['hard'],change,why,**kwargs)
    c.update(intervention=extra)
    if teacher:c.update(teacher=teacher.name)
    decision=dict(parent=selected['candidate'],teacher=teacher.name if teacher else None,config=c,leaders=front,stall=stall,metrics=d,rollback=stall>=3 and stall%3==0)
    return decision
def dispatch(ticket):
    install()
    if H=='B' and not (OUT/'R2_landing/summary.json').exists():
        status('R1_R2',task='R2 landing CEM',training_enabled=False)
        landing()
    while True:
        check()
        if (OUT/'approved-bare.json').exists() or (Q/'handoff.json').exists():
            status('R1_R2',waiting='cross-host frozen verification',training_enabled=False);return
        rows=registry(2)
        for r in rows:
            if r['score']['passed']:
                proof(r);status('R1_R2',waiting='bare reload passed',training_enabled=False);return
        step=1+sum(r['candidate'].startswith('cycle-') for r in rows)+len(list((OUT/'isolation').glob('cycle-*/*.aborted')))
        name=f'cycle-{H}-{step:05}'
        p=OUT/'decisions'/(name+'.json')
        d=read(p) if p.exists() else recipe(ticket,step,rows)
        if not p.exists():put(p,d)
        parent=OUT/'candidates'/d['parent']/'latest.pt'
        teacher=OUT/d['teacher'] if d['teacher'] else None
        for path in [parent]+([teacher/'summary.json'] if teacher else []):assert path.exists()
        status('R1_R2',candidate=name,mode='bare',change=d['config']['change'],parent=d['parent'],leaders=d['leaders'],last=d['metrics'],stall=d['stall'],
           training_enabled=True,spent=sum(r['trained']['actual'] for r in rows),science_gate='NOT_PASSED',delivery_gate='PENDING')
        try:run(name,d['config'],parent,teacher)
        except (ArithmeticError,FloatingPointError) as error:
            # Numerical faults get retained under a unique id. Parent and original evaluation stay frozen.
            src=OUT/'candidates'/name;dst=OUT/'isolation'/name;dst.parent.mkdir(exist_ok=True)
            if src.exists():os.replace(src,dst)
            put(dst/'reason.aborted',dict(time=time.time(),cause=repr(error),trace=traceback.format_exc(),parent=sha(parent)))
            if sum(1 for q in (OUT/'isolation').glob('cycle-*/*.aborted'))>=3:raise
            continue
def start():
    with lock(WORK/'supervisor.lock'):
        ticket=permit()
        put(Q/'hold-bare',dict(note='change transport at next complete attempt',at=time.time()))
        while running('campaign') or running('ppo') or running('supplement'):
            check();time.sleep(5)
        if (OUT/'approved-bare.json').exists():return
        # Meter is started before collection. It only reads counters and writes the lease.
        threading.Thread(target=consume,daemon=True).start()
        put(WORK/'service.json',dict(pid=os.getpid(),started=time.time(),grant=sha(Q/'service.json')))
        try:dispatch(ticket)
        except InterruptedError as e:status('PAUSED',reason=str(e),training_enabled=False)
        except BaseException as e:
            path=LOG/f'supervisor-error-{int(time.time())}.log';put(path,traceback.format_exc())
            status('BLOCKED',reason=str(path.relative_to(ROOT)),training_enabled=False,error=type(e).__name__);raise
if __name__=='__main__':
    if sys.argv[1:]==['grant']:grant()
    elif len(sys.argv)==1:start()
    else:raise SystemExit(2)
