"""Controlled replay of human training proposals with an auxiliary retention term."""
from host_gate import require_worker
require_worker()
from moment_run import *
import moment_run as last
import retention_study as study
def module_ids():
    return {n:sha('src/'+n) for n in ['retention_study.py','retention_run.py']}
def issue_retention():
    assert H=='A'
    last.permit_moment();v=verify()
    ticket=Q/'retention-ppo.json';assert not ticket.exists()
    put(ticket,dict(issuer='A',scope='A1-R',stop_after='A1-R',mode='bare',trainable='human',roles=['A','B'],lock=valid(),at=time.time(),
          expires=v['expires'],prior=sha(Q/'moment.json'),source=module_ids(),survey=sha(Q/'paired-loading.json')))
def permit_retention():
    last.permit_moment();v=verify();q=read(Q/'retention-ppo.json')
    assert H in q['roles'] and q['scope']==q['stop_after']=='A1-R' and q['issuer']=='A' and q['mode']=='bare' and q['trainable']=='human'
    assert q['expires']==v['expires'] and q['lock']==valid() and q['source']==module_ids() and q['prior']==sha(Q/'moment.json')
    assert q['survey']==sha(Q/'paired-loading.json') and len(study.witnesses())==2
def choose_seed(rows,front,j,rollback):
    if rollback or (H=='A' and j%8==0):return front['balanced']
    pool=[r for r in rows if r['score']['ratio'] and not r['score']['missing'] and r['score']['strict']>=14 and r['score']['hard']<=3 and r['candidate'].startswith('cycle-')]
    if not pool:return front['balanced']
    recent=[r for r in pool if r['change'].startswith('retention_')]
    safe=[r for r in pool if r['score']['strict']>=17 and r['score']['hard']==0]
    if H=='B' and j%4==0 and safe:return min(safe,key=lambda r:(-r['score']['hits'], -r['score']['strict'],max(r['score']['ratio'])))['candidate']
    if j%6 in (1,2,4,5) and recent:pool=recent
    elif j%6 in (0,3) and safe:pool=safe
    def merit(r):
        q=r['score'];a=q['ratio']
        target=[2.4,3.35,1.29,1.15,2.35,2.03][j%6]
        return target*a[1]+a[3]+.13*a[4]+.12*a[6]+.034*(24-q['strict'])+.061*q['hard']
    return min(pool,key=merit)['candidate']
def match(rows,front,j,rollback):
    # Pre-specified, chronological controls. Never choose a control based on its development response to PPO.
    used={read(OUT/'candidates'/r['candidate']/'config.json')['retention']['comparison'] for r in rows if r['change'].startswith('retention_')}
    if len(used-{None})>=(6 if H=='A' else 3):return None
    for r in sorted(rows,key=lambda v:v['time']):
        if not r['change'].startswith('moment_') or r['candidate'] in used:continue
        if rollback and r['trained']['lineage']!=next(u for u in rows if u['candidate']==front['balanced'])['trained']['snapshot']:continue
        path=OUT/'candidates'/r['candidate'];q=read(path/'search/summary.json')
        if any(study.accept(row) for row in q['validation'][q['selected']]['all']):return r
    return None
def recipe_retention(ticket,step,rows):
    permit_retention();v=verify()
    _,front,stall,_=s.analysis(rows,step)
    j=sum(r['change'].startswith('retention_') for r in rows)
    rollback=stall>=3 and stall%3==0
    target=match(rows,front,j,rollback)
    level=(j+int(H=='B'))%4
    reg=study.plan(target['candidate'] if target else None,level)
    if target:
        parent=next(r for r in rows if r['trained']['snapshot']==target['trained']['lineage'])
        src=parent['candidate']
        assert not rollback or src==front['balanced']
        cfg=read(OUT/'candidates'/target['candidate']/'config.json')
        assert cfg['parent']==parent['trained']['snapshot']==sha(OUT/'candidates'/src/'latest.pt')
        assert cfg['stride']['parent']==parent['sha'] and cfg['steps']==253952 and cfg['seed']==target['seed']
        cfg.update(retention=reg,aux=reg['coefficient'],retention_ticket=sha(Q/'retention-ppo.json'),change='retention_paired_'+reg['focus'],
                   expected='preserve successful training trajectories under the same initial actor, optimizer, seed and PPO budget')
        return dict(config=cfg,teacher=None,parent=src,leaders=front,metrics=classify(parent),stall=stall,rollback=rollback)
    src=choose_seed(rows,front,j,rollback)
    p=OUT/'candidates'/src;prev=read(p/'config.json')
    parent=next(r for r in rows if r['candidate']==src)
    assert sha(p/'latest.npz')==parent['sha'] and parent['score']['mode']=='bare'
    args={k:prev[k] for k in ['lr_h','kl_stop','mix','reward','onset_weight','aux','bc_steps','keep','bc_lr','rom','speed','fall','lateral_velocity']}
    seed=2642056+2*step+int(H=='B')
    c=study.settings(p/'latest.npz',v,j+int(H=='B'),seed)
    change='retention_new_'+reg['focus']+'_'+c['focus']
    purpose='preserve successful training trajectories during the subsequent PPO updates'
    cfg=proposal('R1_recovery' if H=='A' else 'R2_gait','bare','gait',seed,p/'latest.pt',v['legal'],v['hard'],change,purpose,**args)
    cfg.update(retention=reg,aux=reg['coefficient'],moment_ticket=sha(Q/'moment.json'),stride=c,stride_ticket=sha(Q/'stride.json'),intervention=prev.get('intervention',{}),retention_ticket=sha(Q/'retention-ppo.json'))
    assert cfg['stance']==W['base_reward_weights']['stance'] and all(isinstance(cfg[k],(int,float)) for k in W['base_reward_weights'] if not k.startswith('exo') and k!='saturation')
    if H=='A':cfg.update(practice=prev.get('practice',source.pattern(j)),approval=sha(Q/'stability.json'))
    return dict(config=cfg,teacher=None,parent=src,leaders=front,metrics=classify(parent),stall=stall,rollback=rollback)
def signature_retention():return {**last.signature_moment(),**module_ids()}
def setup_retention():
    study.install_retention()
    s.recipe=recipe_retention
    ppo.signature=block.signature=signature_retention
def pending_retention():
    check()
    marker=Q/'handoff.json'
    if (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():return False
    if not (running('supervisor') and running('stride') and marker.exists()):return False
    d=read(marker)
    return d.get('scope')=='A1-R' and d.get('issuer')=='A' and d.get('approved') is False and d.get('ticket')==sha(Q/'retention-ppo.json')
def transition():
    import verify_idle as audit
    permit_retention()
    with lock(WORK/'transition-audit.lock'):
        while running('observer') and pending_retention():time.sleep(1)
        if not pending_retention():return
        with lock(WORK/'observer.lock'):
            if not pending_retention():return
            audit.configure_extra()
            audit.allowed=pending_retention
            audit.monitor()
def begin_retention():
    permit_retention();marker=Q/'handoff.json'
    with lock(WORK/'retention.lock'):
        msg=dict(scope='A1-R',issuer='A',action='compare retention of verified human actions during on-policy updates',approved=False,ticket=sha(Q/'retention-ppo.json'))
        if (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():return
        if running('supervisor') and not marker.exists():
            with open(marker,'x') as f:f.write(jsonstr(msg))
            launch('retention_run',['transition'],'retention-audit')
        while any(running(t) for t in ['moment','tangent','deep','renew','consistent','exchange','tone','anchor','sustained','stance','pulses','axes','guarded','transfer','finite','contact-fit','stability','wave','stride','ppo','supervisor','observer','transition-audit']):
            check();time.sleep(4)
        if marker.exists():
            if read(marker)!=msg or (OUT/'approved-bare.json').exists():return
            os.replace(marker,LOG/f'maintenance-{int(time.time())}.json')
        if (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():return
        with lock(WORK/'stride.lock'):
            bring();s.install=setup_retention
            if (Q/'observer.json').exists():launch('verify_idle',[],'verify-idle')
            s.start()
def restart_retention():
    if (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():return prior.restore_contact()
    if (ROOT/'STOPPED_AFTER_A1R').exists():raise SystemExit(3)
    if (ROOT/'STOP').exists():
        assert read(ROOT/'STOP')['scope']=='A1-R'
        os.replace(ROOT/'STOP',LOG/f'pause-{time.time_ns()}.json')
    permit_retention()
    if running('retention') or running('ppo') or running('supervisor'):return []
    return [launch('retention_run',[],'retention')]
if __name__=='__main__':
    if sys.argv[1:]==['issue']:issue_retention()
    elif sys.argv[1:]==['transition']:
        transition()
    elif not sys.argv[1:]:begin_retention()
    elif sys.argv[1:]==['--resume','--stop-after','A1-R']:
        with lock(WORK/'resume.lock'):print(restart_retention())
    else:raise SystemExit(2)
