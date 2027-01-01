"""Pre-authorized human-only succession, with an effective moment arm study."""
from host_gate import require_worker
require_worker()
from guarded_run import *
import guarded_run as last
import axis_study as study
def module_ids():
    return {n:sha('src/'+n) for n in ['muscle_axis.py','axis_basis.py','axis_study.py','axis_run.py']}
def issue_axes():
    assert H=='A'
    last.permit_guarded();v=verify()
    ticket=Q/'axes.json';assert not ticket.exists()
    put(ticket,dict(issuer='A',scope='A1-R',stop_after='A1-R',mode='bare',trainable='human',roles=['A','B'],lock=valid(),at=time.time(),
          expires=v['expires'],prior=sha(Q/'guarded.json'),source=module_ids()))
def permit_axes():
    last.permit_guarded();v=verify();q=read(Q/'axes.json')
    assert H in q['roles'] and q['scope']==q['stop_after']=='A1-R' and q['issuer']=='A' and q['mode']=='bare' and q['trainable']=='human'
    assert q['expires']==v['expires'] and q['lock']==valid() and q['source']==module_ids() and q['prior']==sha(Q/'guarded.json')
def parent_axes(rows,front,j,rollback):
    if rollback:return front['balanced']
    valid=[r for r in rows if r['score']['ratio'] and not r['score']['missing'] and r['score']['strict']>=12 and r['score']['hard']<=5]
    if not valid:return front['balanced']
    if j%5==0:return last.retain(rows,front,0,False)
    if j%5==2:
        safe=[r for r in valid if r['score']['strict']>=19 and r['score']['hard']<=1]
        if safe:valid=safe
    if j%5==3:
        return min(valid,key=lambda r:r['score']['median'][3])['candidate']
    # Continue the gait frontier when it improves, even before a candidate is eligible for acceptance.
    def cost(r):
        t=r['score'];u=t['ratio']
        return 1.8*u[3]+[.65,1.9,1.45,.9,3.6][j%5]*u[1]+.15*u[4]+.14*u[6]+.038*(24-t['strict'])+.093*t['hard']
    return min(valid,key=cost)['candidate']
def recipe_axes(ticket,step,rows):
    permit_axes();v=verify()
    _,front,stall,_=s.analysis(rows,step)
    j=sum(r['change'].startswith('axes_') for r in rows)
    rollback=stall>=3 and stall%3==0
    src=parent_axes(rows,front,j,rollback)
    p=OUT/'candidates'/src;prev=read(p/'config.json')
    parent=next(r for r in rows if r['candidate']==src)
    assert sha(p/'latest.npz')==parent['sha'] and parent['score']['mode']=='bare'
    args={k:prev[k] for k in ['lr_h','kl_stop','mix','reward','onset_weight','aux','bc_steps','keep','bc_lr','rom','speed','fall','lateral_velocity']}
    seed=1542056+2*step+int(H=='B')
    c=study.plan_axes(p/'latest.npz',v,j+int(H=='B'),seed)
    change='axes_'+c['focus']
    purpose='test isolated recruitment changes after projecting moving path points and knee translations onto independent joint coordinates'
    cfg=proposal('R1_recovery' if H=='A' else 'R2_gait','bare','gait',seed,p/'latest.pt',v['legal'],v['hard'],change,purpose,**args)
    cfg.update(stride=c,stride_ticket=sha(Q/'stride.json'),intervention=prev.get('intervention',{}),axes=sha(Q/'axes.json'))
    if H=='A':cfg.update(practice=prev.get('practice',source.pattern(j)),approval=sha(Q/'stability.json'))
    return dict(config=cfg,teacher=None,parent=src,leaders=front,metrics=classify(parent),stall=stall,rollback=rollback)
def signature_axes():return {**last.signature_guarded(),**module_ids()}
def setup_axes():
    old.configure_transfer();study.configure_axes()
    opt.optimize=study.study_axes;s.recipe=recipe_axes
    ppo.signature=block.signature=signature_axes
def pending_axes():
    check()
    marker=Q/'handoff.json'
    if (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():return False
    if not (running('supervisor') and running('stride') and marker.exists()):return False
    d=read(marker)
    return d.get('scope')=='A1-R' and d.get('issuer')=='A' and d.get('approved') is False and d.get('ticket')==sha(Q/'axes.json')
def begin_axes():
    permit_axes();marker=Q/'handoff.json'
    with lock(WORK/'axes.lock'):
        msg=dict(scope='A1-R',issuer='A',action='projected muscle leverage',approved=False,ticket=sha(Q/'axes.json'))
        if (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():return
        if running('supervisor') and not marker.exists():
            with open(marker,'x') as f:f.write(jsonstr(msg))
            launch('axis_run',['transition'],'axes-audit')
        while any(running(t) for t in ['guarded','transfer','finite','contact-fit','stability','wave','stride','ppo','supervisor','observer','transition-audit']):
            check();time.sleep(4)
        if marker.exists():
            if read(marker)!=msg or (OUT/'approved-bare.json').exists():return
            os.replace(marker,LOG/f'maintenance-{int(time.time())}.json')
        if (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():return
        with lock(WORK/'stride.lock'):
            bring();s.install=setup_axes
            if (Q/'observer.json').exists():launch('verify_idle',[],'verify-idle')
            s.start()
def restart_axes():
    if (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():return prior.restore_contact()
    if (ROOT/'STOPPED_AFTER_A1R').exists():raise SystemExit(3)
    if (ROOT/'STOP').exists():
        assert read(ROOT/'STOP')['scope']=='A1-R'
        os.replace(ROOT/'STOP',LOG/f'pause-{time.time_ns()}.json')
    permit_axes()
    if running('axes') or running('ppo') or running('supervisor'):return []
    return [launch('axis_run',[],'axes')]
if __name__=='__main__':
    if sys.argv[1:]==['issue']:issue_axes()
    elif sys.argv[1:]==['transition']:
        permit_axes();previous.pending_finite=pending_axes;previous.transition()
    elif not sys.argv[1:]:begin_axes()
    elif sys.argv[1:]==['--resume','--stop-after','A1-R']:
        with lock(WORK/'resume.lock'):print(restart_axes())
    else:raise SystemExit(2)
