"""Fit both knee and vertical load on matching training starts. No device optimization."""
from host_gate import require_worker
require_worker()
from joint_run import *
import joint_run as last
import paired_study as study
import direct_store
def module_ids():
    return {n:sha('src/'+n) for n in ('paired_direction.py','matched_progress.py','paired_study.py','paired_run.py','search_cache.py')}
def issue_paired():
    assert H=='A'
    last.permit_joint();v=verify()
    ticket=Q/'paired.json';assert not ticket.exists()
    put(ticket,dict(issuer='A',scope='A1-R',stop_after='A1-R',mode='bare',trainable='human',roles=['A','B'],lock=valid(),at=time.time(),
          expires=v['expires'],prior=sha(Q/'joint.json'),source=module_ids(),force=sha(study.REF),survey=sha(study.SOURCE),raw=sha(study.WINDOW),target=arr(study.templates())))
def permit_paired():
    last.permit_joint();v=verify();q=read(Q/'paired.json')
    assert H in q['roles'] and q['scope']==q['stop_after']=='A1-R' and q['issuer']=='A' and q['mode']=='bare' and q['trainable']=='human'
    assert q['expires']==v['expires'] and q['lock']==valid() and q['source']==module_ids() and q['prior']==sha(Q/'joint.json')
    assert q['target']==arr(study.templates()) and q['survey']==sha(study.SOURCE) and q['raw']==sha(study.WINDOW) and len(study.evidence()[0])>=8
    assert q['force']==sha(study.REF) and study.signals_reference()['n']==7
def merit_force(r):
    q=r['score'];x=q['ratio']
    return x[3]+.34*x[1]+.08*x[4]+.035*(24-q['strict'])
def choose_seed(rows,front,j,rollback):
    if rollback or (H=='A' and j%8==0):return front['balanced']
    pool=[r for r in rows if r['score']['ratio'] and not r['score']['missing'] and r['score']['strict']>=14 and r['score']['hard']<=3 and r['candidate'].startswith('cycle-')]
    if not pool:return front['balanced']
    recent=[r for r in pool if r['change'].startswith('paired_')]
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
def recipe_paired(ticket,step,rows):
    permit_paired();v=verify()
    _,front,stall,_=s.analysis(rows,step)
    j=sum(r['change'].startswith('paired_') for r in rows)
    rollback=stall>=3 and stall%3==0
    src=choose_seed(rows,front,j,rollback)
    p=OUT/'candidates'/src;prev=read(p/'config.json')
    parent=next(r for r in rows if r['candidate']==src)
    assert sha(p/'latest.npz')==parent['sha'] and parent['score']['mode']=='bare'
    args={k:prev[k] for k in ['lr_h','kl_stop','mix','reward','onset_weight','aux','bc_steps','keep','bc_lr','rom','speed','fall','lateral_velocity']}
    seed=3042056+2*step+int(H=='B')
    c=study.settings(p/'latest.npz',v,j+int(H=='B'),seed)
    change='paired_'+c['variant']
    purpose='seek simultaneous reductions of knee and vertical force errors on matched legal training starts'
    cfg=proposal('R1_recovery' if H=='A' else 'R2_gait','bare','gait',seed,p/'latest.pt',v['legal'],v['hard'],change,purpose,**args)
    cfg.update(stride=c,stride_ticket=sha(Q/'stride.json'),intervention=prev.get('intervention',{}),paired_ticket=sha(Q/'paired.json'))
    assert cfg['stance']==W['base_reward_weights']['stance'] and all(isinstance(cfg[k],(int,float)) for k in W['base_reward_weights'] if not k.startswith('exo') and k!='saturation')
    if H=='A':cfg.update(practice=prev.get('practice',source.pattern(j)),approval=sha(Q/'stability.json'))
    return dict(config=cfg,teacher=None,parent=src,leaders=front,metrics=classify(parent),stall=stall,rollback=rollback)
def signature_paired():return {**last.signature_joint(),**module_ids()}
def setup_paired():
    study.install_paired()
    direct_store.install()
    s.recipe=recipe_paired
    ppo.signature=block.signature=signature_paired
def pending_paired():
    check()
    marker=Q/'handoff.json'
    if (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():return False
    if not (running('supervisor') and running('stride') and marker.exists()):return False
    d=read(marker)
    return d.get('scope')=='A1-R' and d.get('issuer')=='A' and d.get('approved') is False and d.get('ticket')==sha(Q/'paired.json')
def transition():
    import verify_idle as audit
    permit_paired()
    with lock(WORK/'transition-audit.lock'):
        while running('observer') and pending_paired():time.sleep(1)
        if not pending_paired():return
        with lock(WORK/'observer.lock'):
            if not pending_paired():return
            audit.configure_extra()
            audit.allowed=pending_paired
            audit.monitor()
def begin_paired():
    permit_paired();marker=Q/'handoff.json'
    with lock(WORK/'paired.lock'):
        msg=dict(scope='A1-R',issuer='A',action='constrain knee and load on matched training starts',approved=False,ticket=sha(Q/'paired.json'))
        if (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():return
        if running('supervisor') and not marker.exists():
            with open(marker,'x') as f:f.write(jsonstr(msg))
            launch('paired_run',['transition'],'paired-audit')
        while any(running(t) for t in ['joint','impact','grid','retention','moment','tangent','deep','renew','consistent','exchange','tone','anchor','sustained','stance','pulses','axes','guarded','transfer','finite','contact-fit','stability','wave','stride','ppo','supervisor','observer','transition-audit']):
            check();time.sleep(4)
        if marker.exists():
            if read(marker)!=msg or (OUT/'approved-bare.json').exists():return
            os.replace(marker,LOG/f'maintenance-{int(time.time())}.json')
        if (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():return
        with lock(WORK/'stride.lock'):
            bring();s.install=setup_paired
            if (Q/'observer.json').exists():launch('verify_idle',[],'verify-idle')
            s.start()
def restart_paired():
    if (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():return prior.restore_contact()
    if (ROOT/'STOPPED_AFTER_A1R').exists():raise SystemExit(3)
    if (ROOT/'STOP').exists():
        assert read(ROOT/'STOP')['scope']=='A1-R'
        os.replace(ROOT/'STOP',LOG/f'pause-{time.time_ns()}.json')
    permit_paired()
    if running('paired') or running('ppo') or running('supervisor'):return []
    return [launch('paired_run',[],'paired')]
if __name__=='__main__':
    if sys.argv[1:]==['issue']:issue_paired()
    elif sys.argv[1:]==['transition']:
        transition()
    elif not sys.argv[1:]:begin_paired()
    elif sys.argv[1:]==['--resume','--stop-after','A1-R']:
        with lock(WORK/'resume.lock'):print(restart_paired())
    else:raise SystemExit(2)
