"""Pre-authorized human-only succession, with measured training-only pulse responses."""
from host_gate import require_worker
require_worker()
from axis_run import *
import axis_run as last
import pulse_study as study
def module_ids():
    return {n:sha('src/'+n) for n in ['strike_probe.py','response_dictionary.py','pulse_study.py','pulse_run.py']}
def issue_pulses():
    assert H=='A'
    last.permit_axes();v=verify()
    ticket=Q/'pulses.json';assert not ticket.exists()
    put(ticket,dict(issuer='A',scope='A1-R',stop_after='A1-R',mode='bare',trainable='human',roles=['A','B'],lock=valid(),at=time.time(),
          expires=v['expires'],prior=sha(Q/'axes.json'),source=module_ids()))
def permit_pulses():
    last.permit_axes();v=verify();q=read(Q/'pulses.json')
    assert H in q['roles'] and q['scope']==q['stop_after']=='A1-R' and q['issuer']=='A' and q['mode']=='bare' and q['trainable']=='human'
    assert q['expires']==v['expires'] and q['lock']==valid() and q['source']==module_ids() and q['prior']==sha(Q/'axes.json')
def parent_pulses(rows,front,j,rollback):
    if rollback:return front['balanced']
    valid=[r for r in rows if r['score']['ratio'] and not r['score']['missing'] and r['score']['strict']>=12 and r['score']['hard']<=5]
    if not valid:return front['balanced']
    a=j%6
    if a==0:return front['balanced']
    if a in (2,4):
        quiet=[r for r in valid if r['score']['strict']>=18 and r['score']['hard']<=1]
        if quiet:valid=quiet
    elif a==3:
        range_ok=[r for r in valid if r['score']['hard']==0]
        if range_ok:valid=range_ok
    def cost(r):
        t=r['score'];u=t['ratio']
        return u[3]+[.35,.8,2.1,1.1,1.5,4.2][a]*u[1]+.21*u[4]+.14*u[6]+.041*(24-t['strict'])+(.03 if a==1 else .13)*t['hard']
    return min(valid,key=cost)['candidate']
def recipe_pulses(ticket,step,rows):
    permit_pulses();v=verify()
    _,front,stall,_=s.analysis(rows,step)
    j=sum(r['change'].startswith('pulses_') for r in rows)
    rollback=stall>=3 and stall%3==0
    src=parent_pulses(rows,front,j,rollback)
    p=OUT/'candidates'/src;prev=read(p/'config.json')
    parent=next(r for r in rows if r['candidate']==src)
    assert sha(p/'latest.npz')==parent['sha'] and parent['score']['mode']=='bare'
    args={k:prev[k] for k in ['lr_h','kl_stop','mix','reward','onset_weight','aux','bc_steps','keep','bc_lr','rom','speed','fall','lateral_velocity']}
    seed=1642056+2*step+int(H=='B')
    c=study.pulse_plan(p/'latest.npz',v,j+int(H=='B'),seed)
    change='pulses_'+c['focus']
    purpose='test paired impulse responses of 11 muscles on both sides of a genuine training heel strike'
    cfg=proposal('R1_recovery' if H=='A' else 'R2_gait','bare','gait',seed,p/'latest.pt',v['legal'],v['hard'],change,purpose,**args)
    cfg.update(stride=c,stride_ticket=sha(Q/'stride.json'),intervention=prev.get('intervention',{}),pulses=sha(Q/'pulses.json'))
    if H=='A':cfg.update(practice=prev.get('practice',source.pattern(j)),approval=sha(Q/'stability.json'))
    return dict(config=cfg,teacher=None,parent=src,leaders=front,metrics=classify(parent),stall=stall,rollback=rollback)
def signature_pulses():return {**last.signature_axes(),**module_ids()}
def setup_pulses():
    old.configure_transfer();study.configure_pulses()
    opt.optimize=study.study_pulses;s.recipe=recipe_pulses
    ppo.signature=block.signature=signature_pulses
def pending_pulses():
    check()
    marker=Q/'handoff.json'
    if (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():return False
    if not (running('supervisor') and running('stride') and marker.exists()):return False
    d=read(marker)
    return d.get('scope')=='A1-R' and d.get('issuer')=='A' and d.get('approved') is False and d.get('ticket')==sha(Q/'pulses.json')
def begin_pulses():
    permit_pulses();marker=Q/'handoff.json'
    with lock(WORK/'pulses.lock'):
        msg=dict(scope='A1-R',issuer='A',action='paired activation differences',approved=False,ticket=sha(Q/'pulses.json'))
        if (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():return
        if running('supervisor') and not marker.exists():
            with open(marker,'x') as f:f.write(jsonstr(msg))
            launch('pulse_run',['transition'],'pulses-audit')
        while any(running(t) for t in ['axes','guarded','transfer','finite','contact-fit','stability','wave','stride','ppo','supervisor','observer','transition-audit']):
            check();time.sleep(4)
        if marker.exists():
            if read(marker)!=msg or (OUT/'approved-bare.json').exists():return
            os.replace(marker,LOG/f'maintenance-{int(time.time())}.json')
        if (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():return
        with lock(WORK/'stride.lock'):
            bring();s.install=setup_pulses
            if (Q/'observer.json').exists():launch('verify_idle',[],'verify-idle')
            s.start()
def restart_pulses():
    if (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():return prior.restore_contact()
    if (ROOT/'STOPPED_AFTER_A1R').exists():raise SystemExit(3)
    if (ROOT/'STOP').exists():
        assert read(ROOT/'STOP')['scope']=='A1-R'
        os.replace(ROOT/'STOP',LOG/f'pause-{time.time_ns()}.json')
    permit_pulses()
    if running('pulses') or running('ppo') or running('supervisor'):return []
    return [launch('pulse_run',[],'pulses')]
if __name__=='__main__':
    if sys.argv[1:]==['issue']:issue_pulses()
    elif sys.argv[1:]==['transition']:
        permit_pulses();previous.pending_finite=pending_pulses;previous.transition()
    elif not sys.argv[1:]:begin_pulses()
    elif sys.argv[1:]==['--resume','--stop-after','A1-R']:
        with lock(WORK/'resume.lock'):print(restart_pulses())
    else:raise SystemExit(2)
