"""Pre-authorized human-only succession, with training-only orbital alternatives."""
from host_gate import require_worker
require_worker()
from stance_bridge import *
import stance_bridge as last
import anchor_study as study
def module_ids():
    return {n:sha('src/'+n) for n in ['alternative.py','anchor_study.py','anchor_run.py']}
def issue_anchor():
    assert H=='A'
    last.permit_fixed();v=verify()
    ticket=Q/'anchor.json';assert not ticket.exists()
    put(ticket,dict(issuer='A',scope='A1-R',stop_after='A1-R',mode='bare',trainable='human',roles=['A','B'],lock=valid(),at=time.time(),
          expires=v['expires'],prior=sha(Q/'sustained.json'),source=module_ids()))
def permit_anchor():
    last.permit_fixed();v=verify();q=read(Q/'anchor.json')
    assert H in q['roles'] and q['scope']==q['stop_after']=='A1-R' and q['issuer']=='A' and q['mode']=='bare' and q['trainable']=='human'
    assert q['expires']==v['expires'] and q['lock']==valid() and q['source']==module_ids() and q['prior']==sha(Q/'sustained.json')
def choose_seed(rows,front,j,rollback):
    if rollback:return front['balanced'],None
    options=study.pick_sources(rows,OUT/'candidates')
    selected=[r for r in rows if r['change'].startswith('anchor_') and not r['score']['missing'] and r['score']['strict']>=10 and r['score']['hard']<=4 and r['score']['ratio']]
    if j%4==2 and selected:
        def merit(r):
            t=r['score']
            return t['ratio'][3]+1.95*t['ratio'][1]+.21*t['ratio'][4]-.051*t['strict']+.053*t['hard']
        return min(selected,key=merit)['candidate'],None
    if not options:return front['balanced'],None
    item=options[[0,1,0,0,2,0,1,3][j%8]%len(options)]
    return item['parent'],item
def recipe_anchor(ticket,step,rows):
    permit_anchor();v=verify()
    _,front,stall,_=s.analysis(rows,step)
    j=sum(r['change'].startswith('anchor_') for r in rows)
    rollback=stall>=3 and stall%3==0
    src,origin=choose_seed(rows,front,j,rollback)
    p=OUT/'candidates'/src;prev=read(p/'config.json')
    parent=next(r for r in rows if r['candidate']==src)
    assert sha(p/'latest.npz')==parent['sha'] and parent['score']['mode']=='bare'
    args={k:prev[k] for k in ['lr_h','kl_stop','mix','reward','onset_weight','aux','bc_steps','keep','bc_lr','rom','speed','fall','lateral_velocity']}
    seed=1842056+2*step+int(H=='B')
    c=study.plan_branch(p/'latest.npz',v,j+int(H=='B'),seed,origin)
    change='anchor_'+c['focus']
    purpose='refine an unused training proposal with preserved knee loading or use the full-evaluation rollback leader'
    cfg=proposal('R1_recovery' if H=='A' else 'R2_gait','bare','gait',seed,p/'latest.pt',v['legal'],v['hard'],change,purpose,**args)
    cfg.update(stride=c,stride_ticket=sha(Q/'stride.json'),intervention=prev.get('intervention',{}),anchor_ticket=sha(Q/'anchor.json'))
    assert cfg['stance']==W['base_reward_weights']['stance'] and all(isinstance(cfg[k],(int,float)) for k in W['base_reward_weights'] if not k.startswith('exo') and k!='saturation')
    if H=='A':cfg.update(practice=prev.get('practice',source.pattern(j)),approval=sha(Q/'stability.json'))
    return dict(config=cfg,teacher=None,parent=src,leaders=front,metrics=classify(parent),stall=stall,rollback=rollback)
def signature_anchor():return {**last.signature_fixed(),**module_ids()}
def setup_anchor():
    old.configure_transfer();study.install_branch()
    opt.optimize=study.refine_search;s.recipe=recipe_anchor
    ppo.signature=block.signature=signature_anchor
def pending_anchor():
    check()
    marker=Q/'handoff.json'
    if (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():return False
    if not (running('supervisor') and running('stride') and marker.exists()):return False
    d=read(marker)
    return d.get('scope')=='A1-R' and d.get('issuer')=='A' and d.get('approved') is False and d.get('ticket')==sha(Q/'anchor.json')
def begin_anchor():
    permit_anchor();marker=Q/'handoff.json'
    with lock(WORK/'anchor.lock'):
        msg=dict(scope='A1-R',issuer='A',action='refine an unused training proposal',approved=False,ticket=sha(Q/'anchor.json'))
        if (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():return
        if running('supervisor') and not marker.exists():
            with open(marker,'x') as f:f.write(jsonstr(msg))
            launch('anchor_run',['transition'],'anchor-audit')
        while any(running(t) for t in ['sustained','stance','pulses','axes','guarded','transfer','finite','contact-fit','stability','wave','stride','ppo','supervisor','observer','transition-audit']):
            check();time.sleep(4)
        if marker.exists():
            if read(marker)!=msg or (OUT/'approved-bare.json').exists():return
            os.replace(marker,LOG/f'maintenance-{int(time.time())}.json')
        if (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():return
        with lock(WORK/'stride.lock'):
            bring();s.install=setup_anchor
            if (Q/'observer.json').exists():launch('verify_idle',[],'verify-idle')
            s.start()
def restart_anchor():
    if (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():return prior.restore_contact()
    if (ROOT/'STOPPED_AFTER_A1R').exists():raise SystemExit(3)
    if (ROOT/'STOP').exists():
        assert read(ROOT/'STOP')['scope']=='A1-R'
        os.replace(ROOT/'STOP',LOG/f'pause-{time.time_ns()}.json')
    permit_anchor()
    if running('anchor') or running('ppo') or running('supervisor'):return []
    return [launch('anchor_run',[],'anchor')]
if __name__=='__main__':
    if sys.argv[1:]==['issue']:issue_anchor()
    elif sys.argv[1:]==['transition']:
        permit_anchor();previous.pending_finite=pending_anchor;previous.transition()
    elif not sys.argv[1:]:begin_anchor()
    elif sys.argv[1:]==['--resume','--stop-after','A1-R']:
        with lock(WORK/'resume.lock'):print(restart_anchor())
    else:raise SystemExit(2)
