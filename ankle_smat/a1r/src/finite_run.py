"""Finite excitation targets for the single human actor. A grants both roles at a clean handover."""
from host_gate import require_worker
require_worker()
from contact_run import *
import contact_run as prior
import excitation as fx
import extended_observer as extra
def sources_finite():
    return {n:sha('src/'+n) for n in ['finite_run.py','excitation.py']}
def grant_finite():
    assert H=='A'
    prior.permission();v=verify()
    ticket=Q/'finite.json';assert not ticket.exists()
    put(ticket,dict(issuer='A',scope='A1-R',stop_after='A1-R',mode='bare',trainable='human',roles=['A','B'],
           lock=valid(),at=time.time(),expires=v['expires'],prior=sha(Q/'contact-fit.json'),source=sources_finite()))
def permission_finite():
    prior.permission();v=verify();q=read(Q/'finite.json')
    assert H in q['roles'] and q['scope']==q['stop_after']=='A1-R' and q['issuer']=='A' and q['mode']=='bare' and q['trainable']=='human'
    assert q['expires']==v['expires'] and q['lock']==valid() and q['source']==sources_finite() and q['prior']==sha(Q/'contact-fit.json')
def champion(rows,front,j,rollback):
    if rollback:return front['balanced']
    def external(n):return n if n[6]==H else 'import-'+n
    eligible=[r for r in rows if r['score']['ratio'] and not r['score']['missing'] and r['score']['strict']>=16 and r['score']['hard']<=5]
    stable=[r for r in eligible if r['score']['hard']==0 and r['score']['strict']>=20]
    def quality(r):
        a=r['score']['ratio'];q=r['score']
        return 1.8*a[3]+.95*a[1]+.18*a[4]+.13*a[6]+.025*(24-q['strict'])+.035*q['hard']
    if j%6==0:return external(SAFETY if H=='A' else FORCE)
    if j%6==1:return external(FORCE if H=='A' else SAFETY)
    if j%6==2:return min(stable,key=quality)['candidate'] if stable else external(SAFETY)
    if j%6==4 and eligible:return min(eligible,key=lambda r:r['score']['median'][1]+3*r['score']['median'][3])['candidate']
    if eligible:return min(eligible,key=quality)['candidate']
    return front['balanced']
def recipe_finite(ticket,step,rows):
    permission_finite();v=verify()
    _,front,stall,_=s.analysis(rows,step)
    j=sum(r['change'].startswith('finite_') for r in rows)
    rollback=stall>=3 and stall%3==0
    src=champion(rows,front,j,rollback)
    p=OUT/'candidates'/src;old=read(p/'config.json')
    parent=next((r for r in rows if r['candidate']==src),None)
    if parent is None:parent=read(ROOT/'exchange/contact'/src.removeprefix('import-')/'full/result.json')
    assert sha(p/'latest.npz')==parent['sha']
    args={k:old[k] for k in ['lr_h','kl_stop','mix','reward','onset_weight','aux','bc_steps','keep','bc_lr','rom','speed','fall','lateral_velocity']}
    seed=1242056+2*step+int(H=='B')
    c=fx.spec(p/'latest.npz',v,j+int(H=='B'),seed)
    cfg=proposal('R1_recovery' if H=='A' else 'R2_gait','bare','gait',seed,p/'latest.pt',v['legal'],v['hard'],'finite_'+c['focus'],
        'test finite knee, hip and ankle excitation targets in saturated loading phases against a training-only retention check',**args)
    cfg.update(stride=c,stride_ticket=sha(Q/'stride.json'),intervention=old.get('intervention',{}),contact=sha(Q/'contact-fit.json'),finite=sha(Q/'finite.json'))
    if H=='A':cfg.update(practice=old.get('practice',source.pattern(j)),approval=sha(Q/'stability.json'))
    return dict(config=cfg,teacher=None,parent=src,leaders=front,metrics=classify(parent),stall=stall,rollback=rollback)
def signature_finite():return {**prior.signature_new(),**sources_finite()}
def configure_finite():
    prior.configure();fx.configure()
    opt.optimize=fx.search_finite;s.recipe=recipe_finite
    ppo.signature=block.signature=signature_finite
def pending_finite():
    check()
    if (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():return False
    if not (running('supervisor') and running('stride') and (Q/'handoff.json').exists()):return False
    d=read(Q/'handoff.json')
    return d.get('scope')=='A1-R' and d.get('issuer')=='A' and d.get('approved') is False and d.get('ticket')==sha(Q/'finite.json')
def transition():
    permission_finite()
    with lock(WORK/'transition-audit.lock'):
        while running('observer') and pending_finite():time.sleep(1)
        if not pending_finite():return
        with lock(WORK/'observer.lock'):
            if not pending_finite():return
            extra.configure_extra()
            extra.monitor_api.allowed=pending_finite;extra.monitor_api.monitor()
def start_finite():
    permission_finite();marker=Q/'handoff.json'
    with lock(WORK/'finite.lock'):
        msg=dict(scope='A1-R',issuer='A',action='finite excitation study',approved=False,ticket=sha(Q/'finite.json'))
        if (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():return
        if running('supervisor') and not marker.exists():
            with open(marker,'x') as f:f.write(jsonstr(msg))
            launch('finite_run',['transition'],'finite-audit')
        while any(running(t) for t in ['contact-fit','stability','wave','stride','ppo','supervisor','observer','transition-audit']):
            check();time.sleep(4)
        if marker.exists():
            if read(marker)!=msg or (OUT/'approved-bare.json').exists():return
            os.replace(marker,LOG/f'maintenance-{int(time.time())}.json')
        if (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():return
        with lock(WORK/'stride.lock'):
            bring();s.install=configure_finite
            if (Q/'observer.json').exists():launch('extended_observer',[],'extended-observer')
            s.start()
def resume_finite():
    if (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():return prior.restore_contact()
    if (ROOT/'STOPPED_AFTER_A1R').exists():raise SystemExit(3)
    if (ROOT/'STOP').exists():
        assert read(ROOT/'STOP')['scope']=='A1-R'
        os.replace(ROOT/'STOP',LOG/f'pause-{time.time_ns()}.json')
    permission_finite()
    if running('finite') or running('ppo') or running('supervisor'):return []
    return [launch('finite_run',[],'finite')]
if __name__=='__main__':
    if sys.argv[1:]==['issue']:grant_finite()
    elif sys.argv[1:]==['transition']:transition()
    elif not sys.argv[1:]:start_finite()
    elif sys.argv[1:]==['--resume','--stop-after','A1-R']:
        with lock(WORK/'resume.lock'):print(resume_finite())
    else:raise SystemExit(2)
