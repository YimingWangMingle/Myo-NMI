"""Single-actor human recovery or explicit inter-leg load transfer. Stop at the Bare gate."""
from host_gate import require_worker
require_worker()
from renew_human import *
import consistent_run as last
import consistent_study as study
def module_ids():
    return {n:sha('src/'+n) for n in ['recovery_replay.py','refresh_library.py','refresh_fit.py','load_credit.py','renew_human.py','renew_run.py']}
def issue_renew():
    assert H=='A'
    last.permit_consistent();v=verify()
    ticket=Q/'renew.json';assert not ticket.exists()
    put(ticket,dict(issuer='A',scope='A1-R',stop_after='A1-R',mode='bare',trainable='human',roles=['A','B'],lock=valid(),at=time.time(),
          expires=v['expires'],prior=sha(Q/'consistent.json'),source=module_ids(),survey=sha(Q/'paired-loading.json')))
def permit_renew():
    last.permit_consistent();v=verify();q=read(Q/'renew.json')
    assert H in q['roles'] and q['scope']==q['stop_after']=='A1-R' and q['issuer']=='A' and q['mode']=='bare' and q['trainable']=='human'
    assert q['expires']==v['expires'] and q['lock']==valid() and q['source']==module_ids() and q['prior']==sha(Q/'consistent.json')
    assert q['survey']==sha(Q/'paired-loading.json') and len(study.witnesses())==2
def recipe_renew(ticket,step,rows):
    permit_renew();v=verify()
    _,front,stall,_=s.analysis(rows,step)
    j=sum(r['change'].startswith('renew_') for r in rows)
    return selection(H,v,step,rows,front,stall,j)
def signature_renew():return {**last.signature_consistent(),**module_ids()}
def setup_renew():
    install_mode(H)
    s.recipe=recipe_renew
    ppo.signature=block.signature=signature_renew
def pending_renew():
    check()
    marker=Q/'handoff.json'
    if (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():return False
    if not (running('supervisor') and running('stride') and marker.exists()):return False
    d=read(marker)
    return d.get('scope')=='A1-R' and d.get('issuer')=='A' and d.get('approved') is False and d.get('ticket')==sha(Q/'renew.json')
def begin_renew():
    permit_renew();marker=Q/'handoff.json'
    with lock(WORK/'renew.lock'):
        msg=dict(scope='A1-R',issuer='A',action='refresh the demonstrations and measure both sides at transfer',approved=False,ticket=sha(Q/'renew.json'))
        if (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():return
        if running('supervisor') and not marker.exists():
            with open(marker,'x') as f:f.write(jsonstr(msg))
            launch('renew_run',['transition'],'renew-audit')
        while any(running(t) for t in ['consistent','exchange','tone','anchor','sustained','stance','pulses','axes','guarded','transfer','finite','contact-fit','stability','wave','stride','ppo','supervisor','observer','transition-audit']):
            check();time.sleep(4)
        if marker.exists():
            if read(marker)!=msg or (OUT/'approved-bare.json').exists():return
            os.replace(marker,LOG/f'maintenance-{int(time.time())}.json')
        if (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():return
        with lock(WORK/'stride.lock'):
            bring();s.install=setup_renew
            if (Q/'observer.json').exists():launch('verify_idle',[],'verify-idle')
            s.start()
def restart_renew():
    if (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():return prior.restore_contact()
    if (ROOT/'STOPPED_AFTER_A1R').exists():raise SystemExit(3)
    if (ROOT/'STOP').exists():
        assert read(ROOT/'STOP')['scope']=='A1-R'
        os.replace(ROOT/'STOP',LOG/f'pause-{time.time_ns()}.json')
    permit_renew()
    if running('renew') or running('ppo') or running('supervisor'):return []
    return [launch('renew_run',[],'renew')]
if __name__=='__main__':
    if sys.argv[1:]==['issue']:issue_renew()
    elif sys.argv[1:]==['transition']:
        permit_renew();previous.pending_finite=pending_renew;previous.transition()
    elif not sys.argv[1:]:begin_renew()
    elif sys.argv[1:]==['--resume','--stop-after','A1-R']:
        with lock(WORK/'resume.lock'):print(restart_renew())
    else:raise SystemExit(2)
