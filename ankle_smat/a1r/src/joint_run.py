"""Joint training on actual landings and full training starts. No device optimization."""
from host_gate import require_worker
require_worker()
from impact_run import *
import impact_run as last
import joint_study as study
import direct_store
def module_ids():
    return {n:sha('src/'+n) for n in ('joint_response.py','three_strikes.py','joint_study.py','joint_run.py','joint_continue.py')}
def issue_joint():
    assert H=='A'
    last.permit_impact();v=verify()
    ticket=Q/'joint.json';assert not ticket.exists()
    put(ticket,dict(issuer='A',scope='A1-R',stop_after='A1-R',mode='bare',trainable='human',roles=['A','B'],lock=valid(),at=time.time(),
          expires=v['expires'],prior=sha(Q/'impact.json'),source=module_ids(),force=sha(study.REF),survey=sha(study.SOURCE),raw=sha(study.WINDOW),target=arr(study.templates())))
def permit_joint():
    last.permit_impact();v=verify();q=read(Q/'joint.json')
    assert H in q['roles'] and q['scope']==q['stop_after']=='A1-R' and q['issuer']=='A' and q['mode']=='bare' and q['trainable']=='human'
    assert q['expires']==v['expires'] and q['lock']==valid() and q['source']==module_ids() and q['prior']==sha(Q/'impact.json')
    assert q['target']==arr(study.templates()) and q['survey']==sha(study.SOURCE) and q['raw']==sha(study.WINDOW) and len(study.evidence()[0])>=8
    assert q['force']==sha(study.REF) and study.signals_reference()['n']==7
def merit_force(r):
    q=r['score'];x=q['ratio']
    return x[3]+.34*x[1]+.08*x[4]+.035*(24-q['strict'])
def choose_seed(rows,front,j,rollback):
    if rollback or (H=='A' and j%8==0):return front['balanced']
    pool=[r for r in rows if r['score']['ratio'] and not r['score']['missing'] and r['score']['strict']>=14 and r['score']['hard']<=3 and r['candidate'].startswith('cycle-')]
    if not pool:return front['balanced']
    recent=[r for r in pool if r['change'].startswith('joint_')]
    safe=[r for r in pool if r['score']['strict']>=17 and r['score']['hard']==0]
    if j%5==1 and safe:return min(safe,key=merit_force)['candidate']
    if H=='B' and j%4==0 and safe:return min(safe,key=lambda r:(-r['score']['hits'], -r['score']['strict'],max(r['score']['ratio'])))['candidate']
    if j%6 in (1,2,4,5) and recent:pool=recent
    elif j%6 in (0,3) and safe:pool=safe
    def merit(r):
        q=r['score'];a=q['ratio']
        target=[1.23,1.82,.96,1.16,.62,1.69][j%6]
        return target*a[1]+a[3]+.13*a[4]+.12*a[6]+.034*(24-q['strict'])+.061*q['hard']
    return min(pool,key=merit)['candidate']
def recipe_joint(ticket,step,rows):
    permit_joint();v=verify()
    _,front,stall,_=s.analysis(rows,step)
    j=sum(r['change'].startswith('joint_') for r in rows)
    rollback=stall>=3 and stall%3==0
    src=choose_seed(rows,front,j,rollback)
    p=OUT/'candidates'/src;prev=read(p/'config.json')
    parent=next(r for r in rows if r['candidate']==src)
    assert sha(p/'latest.npz')==parent['sha'] and parent['score']['mode']=='bare'
    args={k:prev[k] for k in ['lr_h','kl_stop','mix','reward','onset_weight','aux','bc_steps','keep','bc_lr','rom','speed','fall','lateral_velocity']}
    seed=2942056+2*step+int(H=='B')
    c=study.settings(p/'latest.npz',v,j+int(H=='B'),seed)
    change='joint_'+c['focus']
    purpose='preserve lateral feedback and steady speed while fitting three successive impacts on legal training states'
    cfg=proposal('R1_recovery' if H=='A' else 'R2_gait','bare','gait',seed,p/'latest.pt',v['legal'],v['hard'],change,purpose,**args)
    cfg.update(stride=c,stride_ticket=sha(Q/'stride.json'),intervention=prev.get('intervention',{}),joint_ticket=sha(Q/'joint.json'))
    assert cfg['stance']==W['base_reward_weights']['stance'] and all(isinstance(cfg[k],(int,float)) for k in W['base_reward_weights'] if not k.startswith('exo') and k!='saturation')
    if H=='A':cfg.update(practice=prev.get('practice',source.pattern(j)),approval=sha(Q/'stability.json'))
    return dict(config=cfg,teacher=None,parent=src,leaders=front,metrics=classify(parent),stall=stall,rollback=rollback)
def signature_joint():return {**last.signature_impact(),**module_ids()}
def setup_joint():
    study.install_joint()
    direct_store.install()
    s.recipe=recipe_joint
    ppo.signature=block.signature=signature_joint
def pending_joint():
    check()
    marker=Q/'handoff.json'
    if (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():return False
    if not (running('supervisor') and running('stride') and marker.exists()):return False
    d=read(marker)
    return d.get('scope')=='A1-R' and d.get('issuer')=='A' and d.get('approved') is False and d.get('ticket')==sha(Q/'joint.json')
def transition():
    import verify_idle as audit
    permit_joint()
    with lock(WORK/'transition-audit.lock'):
        while running('observer') and pending_joint():time.sleep(1)
        if not pending_joint():return
        with lock(WORK/'observer.lock'):
            if not pending_joint():return
            audit.configure_extra()
            audit.allowed=pending_joint
            audit.monitor()
def begin_joint():
    permit_joint();marker=Q/'handoff.json'
    with lock(WORK/'joint.lock'):
        msg=dict(scope='A1-R',issuer='A',action='evaluate three-contact training branches and unbranched walking together',approved=False,ticket=sha(Q/'joint.json'))
        if (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():return
        if running('supervisor') and not marker.exists():
            with open(marker,'x') as f:f.write(jsonstr(msg))
            launch('joint_run',['transition'],'joint-audit')
        while any(running(t) for t in ['impact','grid','retention','moment','tangent','deep','renew','consistent','exchange','tone','anchor','sustained','stance','pulses','axes','guarded','transfer','finite','contact-fit','stability','wave','stride','ppo','supervisor','observer','transition-audit']):
            check();time.sleep(4)
        if marker.exists():
            if read(marker)!=msg or (OUT/'approved-bare.json').exists():return
            os.replace(marker,LOG/f'maintenance-{int(time.time())}.json')
        if (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():return
        with lock(WORK/'stride.lock'):
            bring();s.install=setup_joint
            if (Q/'observer.json').exists():launch('verify_idle',[],'verify-idle')
            s.start()
def restart_joint():
    if (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():return prior.restore_contact()
    if (ROOT/'STOPPED_AFTER_A1R').exists():raise SystemExit(3)
    if (ROOT/'STOP').exists():
        assert read(ROOT/'STOP')['scope']=='A1-R'
        os.replace(ROOT/'STOP',LOG/f'pause-{time.time_ns()}.json')
    permit_joint()
    if running('joint') or running('ppo') or running('supervisor'):return []
    return [launch('joint_run',[],'joint')]
if __name__=='__main__':
    if sys.argv[1:]==['issue']:issue_joint()
    elif sys.argv[1:]==['transition']:
        transition()
    elif not sys.argv[1:]:begin_joint()
    elif sys.argv[1:]==['--resume','--stop-after','A1-R']:
        with lock(WORK/'resume.lock'):print(restart_joint())
    else:raise SystemExit(2)
