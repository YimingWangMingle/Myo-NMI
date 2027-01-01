"""Coordinate single-actor policy searches using paired contact directions."""
from host_gate import require_worker
require_worker()
from tone_run import *
import tone_run as last
import exchange_study as study
def module_ids():
    return {n:sha('src/'+n) for n in ['paired_loading.py','exchange_basis.py','exchange_study.py','exchange_run.py']}
def issue_exchange():
    assert H=='A'
    last.permit_tone();v=verify()
    ticket=Q/'exchange.json';assert not ticket.exists()
    put(ticket,dict(issuer='A',scope='A1-R',stop_after='A1-R',mode='bare',trainable='human',roles=['A','B'],lock=valid(),at=time.time(),
          expires=v['expires'],prior=sha(Q/'tone.json'),source=module_ids(),survey=sha(Q/'paired-loading.json')))
def permit_exchange():
    last.permit_tone();v=verify();q=read(Q/'exchange.json')
    assert H in q['roles'] and q['scope']==q['stop_after']=='A1-R' and q['issuer']=='A' and q['mode']=='bare' and q['trainable']=='human'
    assert q['expires']==v['expires'] and q['lock']==valid() and q['source']==module_ids() and q['prior']==sha(Q/'tone.json')
    assert q['survey']==sha(Q/'paired-loading.json') and len(study.witnesses())==2
def choose_seed(rows,front,j,rollback):
    if rollback:return front['balanced']
    if j==0:
        ref=next(v for v in study.witnesses() if v['name'][6]==H)
        match=next(t for t in rows if t['candidate']==ref['name'])
        assert match['sha']==ref['policy']
        return match['candidate']
    pool=[r for r in rows if r['score']['ratio'] and not r['score']['missing'] and r['score']['strict']>=14 and r['score']['hard']<=3 and r['candidate'].startswith('cycle-')]
    if not pool:return front['balanced']
    recent=[r for r in pool if r['change'].startswith('exchange_')]
    safe=[r for r in pool if r['score']['strict']>=17 and r['score']['hard']==0]
    if j%6 in (1,2,4,5) and recent:pool=recent
    elif j%6 in (0,3) and safe:pool=safe
    def merit(r):
        q=r['score'];a=q['ratio']
        target=[2.7,1.4,.57,3.4,1.1,1.85][j%6]
        return target*a[1]+a[3]+.13*a[4]+.12*a[6]+.034*(24-q['strict'])+.061*q['hard']
    return min(pool,key=merit)['candidate']
def recipe_exchange(ticket,step,rows):
    permit_exchange();v=verify()
    _,front,stall,_=s.analysis(rows,step)
    j=sum(r['change'].startswith('exchange_') for r in rows)
    rollback=stall>=3 and stall%3==0
    src=choose_seed(rows,front,j,rollback)
    p=OUT/'candidates'/src;prev=read(p/'config.json')
    parent=next(r for r in rows if r['candidate']==src)
    assert sha(p/'latest.npz')==parent['sha'] and parent['score']['mode']=='bare'
    args={k:prev[k] for k in ['lr_h','kl_stop','mix','reward','onset_weight','aux','bc_steps','keep','bc_lr','rom','speed','fall','lateral_velocity']}
    seed=2042056+2*step+int(H=='B')
    c=study.plan_exchange(p/'latest.npz',v,j+int(H=='B'),seed)
    change='exchange_'+c['focus']
    purpose='test simultaneous improvement of loading, push-off and knee angle through the existing feedback network'
    cfg=proposal('R1_recovery' if H=='A' else 'R2_gait','bare','gait',seed,p/'latest.pt',v['legal'],v['hard'],change,purpose,**args)
    cfg.update(stride=c,stride_ticket=sha(Q/'stride.json'),intervention=prev.get('intervention',{}),exchange_ticket=sha(Q/'exchange.json'))
    assert cfg['stance']==W['base_reward_weights']['stance'] and all(isinstance(cfg[k],(int,float)) for k in W['base_reward_weights'] if not k.startswith('exo') and k!='saturation')
    if H=='A':cfg.update(practice=prev.get('practice',source.pattern(j)),approval=sha(Q/'stability.json'))
    return dict(config=cfg,teacher=None,parent=src,leaders=front,metrics=classify(parent),stall=stall,rollback=rollback)
def signature_exchange():return {**last.signature_tone(),**module_ids()}
def setup_exchange():
    old.configure_transfer();study.install_branch()
    opt.optimize=study.search_exchange;s.recipe=recipe_exchange
    ppo.signature=block.signature=signature_exchange
def pending_exchange():
    check()
    marker=Q/'handoff.json'
    if (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():return False
    if not (running('supervisor') and running('stride') and marker.exists()):return False
    d=read(marker)
    return d.get('scope')=='A1-R' and d.get('issuer')=='A' and d.get('approved') is False and d.get('ticket')==sha(Q/'exchange.json')
def begin_exchange():
    permit_exchange();marker=Q/'handoff.json'
    with lock(WORK/'exchange.lock'):
        msg=dict(scope='A1-R',issuer='A',action='test paired loading and push-off',approved=False,ticket=sha(Q/'exchange.json'))
        if (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():return
        if running('supervisor') and not marker.exists():
            with open(marker,'x') as f:f.write(jsonstr(msg))
            launch('exchange_run',['transition'],'exchange-audit')
        while any(running(t) for t in ['tone','anchor','sustained','stance','pulses','axes','guarded','transfer','finite','contact-fit','stability','wave','stride','ppo','supervisor','observer','transition-audit']):
            check();time.sleep(4)
        if marker.exists():
            if read(marker)!=msg or (OUT/'approved-bare.json').exists():return
            os.replace(marker,LOG/f'maintenance-{int(time.time())}.json')
        if (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():return
        with lock(WORK/'stride.lock'):
            bring();s.install=setup_exchange
            if (Q/'observer.json').exists():launch('verify_idle',[],'verify-idle')
            s.start()
def restart_exchange():
    if (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():return prior.restore_contact()
    if (ROOT/'STOPPED_AFTER_A1R').exists():raise SystemExit(3)
    if (ROOT/'STOP').exists():
        assert read(ROOT/'STOP')['scope']=='A1-R'
        os.replace(ROOT/'STOP',LOG/f'pause-{time.time_ns()}.json')
    permit_exchange()
    if running('exchange') or running('ppo') or running('supervisor'):return []
    return [launch('exchange_run',[],'exchange')]
if __name__=='__main__':
    if sys.argv[1:]==['issue']:issue_exchange()
    elif sys.argv[1:]==['transition']:
        permit_exchange();previous.pending_finite=pending_exchange;previous.transition()
    elif not sys.argv[1:]:begin_exchange()
    elif sys.argv[1:]==['--resume','--stop-after','A1-R']:
        with lock(WORK/'resume.lock'):print(restart_exchange())
    else:raise SystemExit(2)
