"""Interleave training-bank load-transfer studies with stability rollbacks on the A1-R worker."""
from host_gate import require_worker
require_worker()
from finite_run import *
import finite_run as previous
import transfer_fit as transfer
def modules():
    return {n:sha('src/'+n) for n in ['transfer_basis.py','transfer_fit.py','transfer_run.py','support_profile.py']}
def issue_transfer():
    assert H=='A'
    previous.permission_finite();v=verify()
    ticket=Q/'transfer.json';assert not ticket.exists()
    put(ticket,dict(issuer='A',scope='A1-R',stop_after='A1-R',mode='bare',trainable='human',roles=['A','B'],lock=valid(),at=time.time(),
          expires=v['expires'],prior=sha(Q/'finite.json'),source=modules()))
def permit_transfer():
    previous.permission_finite()
    v=verify();q=read(Q/'transfer.json')
    assert H in q['roles'] and q['scope']==q['stop_after']=='A1-R' and q['issuer']=='A' and q['mode']=='bare' and q['trainable']=='human'
    assert q['expires']==v['expires'] and q['lock']==valid() and q['source']==modules() and q['prior']==sha(Q/'finite.json')
def origin(rows,front,j,rollback):
    if rollback:return front['balanced']
    def imported(n):return n if n[6]==H else 'import-'+n
    if j==0:return imported(SAFETY if H=='A' else FORCE)
    if j==1:return imported(FORCE if H=='A' else SAFETY)
    candidates=[r for r in rows if r['score']['ratio'] and not r['score']['missing'] and r['score']['strict']>=15 and r['score']['hard']<=6]
    if not candidates:return front['balanced']
    def cost(r):
        a=r['score']['ratio'];q=r['score']
        return 1.9*a[3]+1.1*a[1]+.17*a[4]+.13*a[6]+.018*(24-q['strict'])+.034*q['hard']
    if j%6==3:
        safe=[r for r in candidates if r['score']['hard']==0 and r['score']['strict']>=20]
        return min(safe,key=cost)['candidate'] if safe else imported(SAFETY)
    if j%6==4:return min(candidates,key=lambda r:r['score']['median'][1]+r['score']['median'][3]*5.)['candidate']
    if j%6==2:return min(candidates,key=lambda r:r['score']['median'][3])['candidate']
    return min(candidates,key=cost)['candidate']
def assemble(ticket,step,rows):
    permit_transfer();v=verify()
    _,front,stall,_=s.analysis(rows,step)
    j=sum(r['change'].startswith('transfer_') for r in rows)
    rollback=stall>=3 and stall%3==0
    src=origin(rows,front,j,rollback)
    p=OUT/'candidates'/src;old=read(p/'config.json')
    parent=next((r for r in rows if r['candidate']==src),None)
    if parent is None:parent=read(ROOT/'exchange/contact'/src.removeprefix('import-')/'full/result.json')
    assert sha(p/'latest.npz')==parent['sha'] and parent['score']['mode']=='bare'
    args={k:old[k] for k in ['lr_h','kl_stop','mix','reward','onset_weight','aux','bc_steps','keep','bc_lr','rom','speed','fall','lateral_velocity']}
    seed=1342056+2*step+int(H=='B')
    c=transfer.transfer_plan(p/'latest.npz',v,j+2*int(H=='B'),seed)
    change='transfer_'+c['focus']
    purpose='improve load transfer near heel strike by projecting recruitment timing on the existing actor and evolving feedback in the training bank'
    if j%8==5 and not args['reward']['weights'][0]:
        # Explicit control for a carry-over ablation on a newly qualified safety or lower force parent.
        c=None;change='transfer_restore_loading'
        args['reward']=dict(args['reward'],weights=[1.8]+args['reward']['weights'][1:])
        purpose='restore the ablated loading-knee weight alone in a parent without this training term'
    cfg=proposal('R1_recovery' if H=='A' else 'R2_gait','bare','gait',seed,p/'latest.pt',v['legal'],v['hard'],change,purpose,**args)
    cfg.update(stride=c,stride_ticket=sha(Q/'stride.json'),intervention=old.get('intervention',{}),transfer=sha(Q/'transfer.json'))
    if H=='A':cfg.update(practice=old.get('practice',source.pattern(j)),approval=sha(Q/'stability.json'))
    return dict(config=cfg,teacher=None,parent=src,leaders=front,metrics=classify(parent),stall=stall,rollback=rollback)
def signature_transfer():return {**previous.signature_finite(),**modules()}
def configure_transfer():
    prior.configure();opt.optimize=transfer.transfer_search;s.recipe=assemble
    ppo.signature=block.signature=signature_transfer
    for fn in [transfer.wf.packet,transfer._original_sweep,transfer.init_worker,ppo.rollout]:fit.ForkingPickler.dumps(fn)
def pending_transfer():
    check()
    marker=Q/'handoff.json'
    if (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():return False
    if not (running('supervisor') and running('stride') and marker.exists()):return False
    d=read(marker)
    return d.get('scope')=='A1-R' and d.get('issuer')=='A' and d.get('approved') is False and d.get('ticket')==sha(Q/'transfer.json')
def transfer_audit():
    permit_transfer()
    previous.pending_finite=pending_transfer
    previous.transition()
def begin():
    permit_transfer();marker=Q/'handoff.json'
    with lock(WORK/'transfer.lock'):
        msg=dict(scope='A1-R',issuer='A',action='training load transfer',approved=False,ticket=sha(Q/'transfer.json'))
        if (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():return
        if running('supervisor') and not marker.exists():
            with open(marker,'x') as f:f.write(jsonstr(msg))
            launch('transfer_run',['transition'],'transfer-audit')
        while any(running(t) for t in ['finite','contact-fit','stability','wave','stride','ppo','supervisor','observer','transition-audit']):
            check();time.sleep(4)
        if marker.exists():
            if read(marker)!=msg or (OUT/'approved-bare.json').exists():return
            os.replace(marker,LOG/f'maintenance-{int(time.time())}.json')
        if (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():return
        with lock(WORK/'stride.lock'):
            bring();s.install=configure_transfer
            if (Q/'observer.json').exists():launch('extended_observer',[],'extended-observer')
            s.start()
def restart():
    if (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():return prior.restore_contact()
    if (ROOT/'STOPPED_AFTER_A1R').exists():raise SystemExit(3)
    if (ROOT/'STOP').exists():
        assert read(ROOT/'STOP')['scope']=='A1-R'
        os.replace(ROOT/'STOP',LOG/f'pause-{time.time_ns()}.json')
    permit_transfer()
    if running('transfer') or running('ppo') or running('supervisor'):return []
    return [launch('transfer_run',[],'transfer')]
if __name__=='__main__':
    if sys.argv[1:]==['issue']:issue_transfer()
    elif sys.argv[1:]==['transition']:transfer_audit()
    elif not sys.argv[1:]:begin()
    elif sys.argv[1:]==['--resume','--stop-after','A1-R']:
        with lock(WORK/'resume.lock'):print(restart())
    else:raise SystemExit(2)
