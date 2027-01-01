"""Test a fixed observation-space symmetry penalty for asymmetric coverage on the training bank."""
from host_gate import require_worker
require_worker()
import forecast_run as old
from forecast_run import *
import paired_risk as paired
def version_pair():return {k:sha('src/'+k) for k in ('paired_risk.py','bilateral_run.py','handover_audit.py')}
def evidence():
    paths=[OUT/f'candidates/cycle-A-{j:05}/search/fit.json' for j in (33,34,35)]
    coverage=np.array([[a['rare'] for a in read(p)['coverage']] for p in paths])
    assert int(coverage[:,0].sum())>0 and int(coverage[:,1].sum())==0
    return {str(p.relative_to(OUT)):sha(p) for p in paths}
def issue_pair():
    old.permit();v=verify()
    assert not (Q/'bilateral.json').exists()
    put(Q/'bilateral.json',dict(issuer=H,scope='A1-R',role='A',stop_after='A1-R',mode='bare',trainable='human',
        source=version_pair(),evidence=evidence(),prior=sha(Q/'forecast.json'),expires=v['expires'],at=time.time()))
def permission():
    old.permit();v=verify()
    a=read(Q/'bilateral.json')
    assert a['issuer']==a['role']==H=='A' and a['scope']==a['stop_after']=='A1-R' and a['mode']=='bare' and a['trainable']=='human'
    assert a['source']==version_pair() and a['prior']==sha(Q/'forecast.json') and a['evidence']==evidence() and a['expires']==v['expires']
def signed():return {**old.forecast_version(),**version_pair()}
def next_trial(ticket,step,rows):
    permission();v=verify()
    before,front,stall,_=s.analysis(rows,step)
    rollback=stall>=3 and stall%3==0
    pool=[r for r in rows if r['score']['strict']>=16 and r['score']['hard']<=4 and r['score']['ratio']]
    revised=[r for r in rows if r['change'].startswith('bilateral_')]
    j=len(revised);parent=next(r for r in rows if r['candidate']==front['balanced'])
    if pool and not rollback:
        if j%5 in [0,1]:
            # Compare aggregate severity after the normal safety and strictness ordering.
            def severity(r):
                p=OUT/'candidates'/r['candidate']/'full'
                return max(float(read(x)['ankle_peak_deg']) for x in p.glob('2-??.json'))
            near=[r for r in pool if r['score']['hard']<=parent['score']['hard'] and r['score']['strict']>=parent['score']['strict']]
            if near:parent=min(near,key=severity)
        elif j%5==2:parent=min(pool,key=lambda r:r['score']['ratio'][3])
        elif j%5==3 and revised:parent=min(revised,key=key)
        else:parent=before
    p=OUT/'candidates'/parent['candidate'];prior=read(p/'config.json')
    assert sha(p/'latest.npz')==parent['sha']
    args={k:prior[k] for k in ['lr_h','kl_stop','mix','reward','onset_weight','aux','bc_steps','keep','bc_lr','rom','speed','fall','lateral_velocity']}
    seed=942056+step
    spec=paired.plan(p/'latest.npz',v,seed,j)
    protect=j%2==1
    c=proposal('R1_recovery','bare','gait',seed,p/'latest.pt',v['legal'],v['hard'],'bilateral_protected' if protect else 'bilateral_forecast',
         'balance rare left and right pre-limit training labels in a regression prior while keeping all simulation trajectories unmodified',**args)
    c.update(stride=spec,forecast=sha(Q/'forecast.json'),bilateral=sha(Q/'bilateral.json'),stride_ticket=sha(Q/'stride.json'),intervention=prior.get('intervention',{}),
        retention_strength=[16.,48.,80.][(j//2)%3] if protect else 0.)
    return dict(config=c,teacher=None,parent=parent['candidate'],leaders=front,metrics=classify(parent),stall=stall,rollback=rollback)
def search_pair(folder,path,c):
    permission();assert c['augmentation']==sha('src/paired_risk.py')
    pc.search(folder,path,c)
def configure_pair():
    old.configure()
    s.recipe=next_trial;pc.regress=paired.supervised;opt.optimize=search_pair
    ppo.signature=signed;block.signature=signed
    paired.check_order()
def service_pair():
    permission()
    with lock(WORK/'bilateral.lock'):
        marker=Q/'handoff.json'
        msg=dict(scope='A1-R',issuer='A',action='bilateral regularizer',approved=False,ticket=sha(Q/'bilateral.json'))
        if (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():return
        if running('supervisor') and not marker.exists():
            with open(marker,'x') as f:f.write(jsonstr(msg))
            launch('handover_audit',[],'transition-audit')
        while any(running(t) for t in ['forecast','retain','stride','ppo','supervisor','observer']):
            check();time.sleep(4)
        if marker.exists():
            if read(marker)!=msg or (OUT/'approved-bare.json').exists():return
            os.replace(marker,LOG/f'maintenance-{int(time.time())}.json')
        if (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():return
        with lock(WORK/'stride.lock'):
            import_parents();s.install=configure_pair
            if (Q/'observer.json').exists():launch('observer',[],'observer')
            s.start()
def resume_pair():
    if H!='A' or (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():return old.resume()
    if (ROOT/'STOPPED_AFTER_A1R').exists():raise SystemExit(3)
    if (ROOT/'STOP').exists():
        assert read(ROOT/'STOP')['scope']=='A1-R'
        os.replace(ROOT/'STOP',LOG/f'pause-{time.time_ns()}.json')
    permission()
    if running('bilateral') or running('ppo') or running('supervisor'):return []
    return [launch('bilateral_run',[],'bilateral')]
if __name__=='__main__':
    if sys.argv[1:]==['issue']:issue_pair()
    elif not sys.argv[1:]:service_pair()
    elif sys.argv[1:]==['--resume','--stop-after','A1-R']:
        with lock(WORK/'resume.lock'):print(resume_pair())
    else:raise SystemExit(2)
