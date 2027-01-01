"""Keep the transfer control loop but measure toe mesh clearance and preserve early human responses."""
from host_gate import require_worker
require_worker()
from transfer_run import *
import transfer_run as old
import guarded_transfer as gt
def own_files():
    return {k:sha('src/'+k) for k in ['toe_release.py','contact_events.py','guarded_transfer.py','guarded_run.py','verify_idle.py','training_buffer.py','packet_audit.py']}
def issue_guarded():
    assert H=='A'
    old.permit_transfer();v=verify()
    ticket=Q/'guarded.json';assert not ticket.exists()
    put(ticket,dict(issuer='A',scope='A1-R',stop_after='A1-R',mode='bare',trainable='human',roles=['A','B'],lock=valid(),at=time.time(),
          expires=v['expires'],prior=sha(Q/'transfer.json'),source=own_files()))
def permit_guarded():
    old.permit_transfer();v=verify();q=read(Q/'guarded.json')
    assert H in q['roles'] and q['scope']==q['stop_after']=='A1-R' and q['issuer']=='A' and q['mode']=='bare' and q['trainable']=='human'
    assert q['expires']==v['expires'] and q['lock']==valid() and q['source']==own_files() and q['prior']==sha(Q/'transfer.json')
def retain(rows,front,j,rollback):
    if rollback:return front['balanced']
    pool=[r for r in rows if r['score']['ratio'] and not r['score']['missing'] and r['score']['strict']>=13 and r['score']['hard']<=2]
    if not pool:return front['balanced']
    def score(r):
        a=r['score']['ratio'];q=r['score']
        return 1.6*a[3]+1.25*a[1]+.3*a[4]+.24*a[6]+.03*(24-q['strict'])+.053*q['hard']
    if j%6==0:
        exact=[r for r in pool if not r['score']['hard'] and r['score']['strict']>=19]
        return min(exact if exact else pool,key=lambda r:(-r['score']['hits'],score(r)))['candidate']
    if j%6==1:return min(pool,key=lambda r:(r['score']['median'][3],score(r)))['candidate']
    if j%6==2:
        settled=[r for r in pool if r['score']['strict']>=19]
        if settled:return min(settled,key=score)['candidate']
    if j%6==3:return front['balanced']
    if j%6==4:return min(pool,key=lambda r:r['score']['median'][1]+3.8*r['score']['median'][3])['candidate']
    return min(pool,key=score)['candidate']
def recipe_guarded(ticket,step,rows):
    permit_guarded();v=verify()
    _,front,stall,_=s.analysis(rows,step)
    j=sum(r['change'].startswith('protected_') for r in rows)
    rollback=stall>=3 and stall%3==0
    src=retain(rows,front,j,rollback)
    p=OUT/'candidates'/src;prev=read(p/'config.json')
    parent=next(r for r in rows if r['candidate']==src)
    assert sha(p/'latest.npz')==parent['sha'] and parent['score']['mode']=='bare'
    args={k:prev[k] for k in ['lr_h','kl_stop','mix','reward','onset_weight','aux','bc_steps','keep','bc_lr','rom','speed','fall','lateral_velocity']}
    seed=1442056+2*step+int(H=='B')
    c=gt.plan_guarded(p/'latest.npz',v,j+3*int(H=='B'),seed)
    change='protected_'+c['focus']
    purpose='preserve early ordinary-state responses while reducing locked knee, toe-mesh recontact, and early load transfer on training trials'
    cfg=proposal('R1_recovery' if H=='A' else 'R2_gait','bare','gait',seed,p/'latest.pt',v['legal'],v['hard'],change,purpose,**args)
    cfg.update(stride=c,stride_ticket=sha(Q/'stride.json'),intervention=prev.get('intervention',{}),guarded=sha(Q/'guarded.json'))
    if H=='A':cfg.update(practice=prev.get('practice',source.pattern(j)),approval=sha(Q/'stability.json'))
    return dict(config=cfg,teacher=None,parent=src,leaders=front,metrics=classify(parent),stall=stall,rollback=rollback)
def signature_guarded():return {**old.signature_transfer(),**own_files()}
def setup_guarded():
    old.configure_transfer();gt.install_guarded()
    opt.optimize=gt.guarded_search;s.recipe=recipe_guarded
    ppo.signature=block.signature=signature_guarded
def pending_guarded():
    check()
    marker=Q/'handoff.json'
    if (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():return False
    if not (running('supervisor') and running('stride') and marker.exists()):return False
    d=read(marker)
    return d.get('scope')=='A1-R' and d.get('issuer')=='A' and d.get('approved') is False and d.get('ticket')==sha(Q/'guarded.json')
def begin_guarded():
    permit_guarded();marker=Q/'handoff.json'
    with lock(WORK/'guarded.lock'):
        msg=dict(scope='A1-R',issuer='A',action='training-only clearance',approved=False,ticket=sha(Q/'guarded.json'))
        if (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():return
        if running('supervisor') and not marker.exists():
            with open(marker,'x') as f:f.write(jsonstr(msg))
            launch('guarded_run',['transition'],'guarded-audit')
        while any(running(t) for t in ['transfer','finite','contact-fit','stability','wave','stride','ppo','supervisor','observer','transition-audit']):
            check();time.sleep(4)
        if marker.exists():
            if read(marker)!=msg or (OUT/'approved-bare.json').exists():return
            os.replace(marker,LOG/f'maintenance-{int(time.time())}.json')
        if (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():return
        with lock(WORK/'stride.lock'):
            bring();s.install=setup_guarded
            if (Q/'observer.json').exists():launch('verify_idle',[],'verify-idle')
            s.start()
def restart_guarded():
    if (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():return prior.restore_contact()
    if (ROOT/'STOPPED_AFTER_A1R').exists():raise SystemExit(3)
    if (ROOT/'STOP').exists():
        assert read(ROOT/'STOP')['scope']=='A1-R'
        os.replace(ROOT/'STOP',LOG/f'pause-{time.time_ns()}.json')
    permit_guarded()
    if running('guarded') or running('ppo') or running('supervisor'):return []
    return [launch('guarded_run',[],'guarded')]
if __name__=='__main__':
    if sys.argv[1:]==['issue']:issue_guarded()
    elif sys.argv[1:]==['transition']:
        permit_guarded();previous.pending_finite=pending_guarded;previous.transition()
    elif not sys.argv[1:]:begin_guarded()
    elif sys.argv[1:]==['--resume','--stop-after','A1-R']:
        with lock(WORK/'resume.lock'):print(restart_guarded())
    else:raise SystemExit(2)
