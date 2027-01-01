"""Cross-host fixed parents, single human actor, capped full-stride learning with training-only regression."""
from host_gate import require_worker
require_worker()
from stride_run import *
import contact_fit as fit
from local import launch
if H=='B':
    import wave_run as source
else:
    import stability as source
    class Combined(Student,source.PracticePPO):
        pass
SAFETY='cycle-A-00049';FORCE='cycle-B-00019'
FILES=['latest.pt','latest.sha.json','latest.npz','trained.json','config.json','full/result.json']
def additions_here():
    return {n:sha('src/'+n) for n in ['contact_run.py','contact_fit.py','wave_fit.py','tempo.py','load_response.py','extended_observer.py','handover_audit.py']}
def manifest(tag):
    folder=ROOT/'exchange/contact'/tag
    record=read(folder/'full/result.json')
    ck=read(folder/'trained.json')
    assert record['candidate']==tag==ck['candidate'] and ck['role']==record['host']==tag[6]
    assert record['sha']==sha(folder/'latest.npz')==ck['model']==record['score']['policy']
    assert record['score']['mode']=='bare' and record['score']['n']==24 and record['config']==sha(folder/'config.json')
    assert sha(folder/'latest.pt')==ck['snapshot']==read(folder/'latest.sha.json')['digest']
    assert read(folder/'config.json')['lock']==valid()
    if tag==SAFETY:assert record['score']['strict']>=22 and record['score']['hard']==0 and not record['score']['passed']
    if tag==FORCE:assert record['score']['median'][3]<.29 and not record['score']['passed']
    return {k:sha(folder/k) for k in FILES}
def grant():
    assert H=='A'
    source.permit_stable();v=verify()
    ticket=Q/'contact-fit.json';assert not ticket.exists()
    put(ticket,dict(issuer='A',scope='A1-R',stop_after='A1-R',mode='bare',trainable='human',roles=['A','B'],lock=valid(),at=time.time(),expires=v['expires'],
          prior={'A':sha(Q/'stability.json'),'B':sha(Q/'wave.json')},source=additions_here(),exchange={n:manifest(n) for n in (SAFETY,FORCE)}))
def permission():
    if H=='A':source.permit_stable()
    elif H=='B':source.permit_wave()
    else:raise RuntimeError('worker')
    v=verify();q=read(Q/'contact-fit.json')
    assert H in q['roles'] and q['scope']==q['stop_after']=='A1-R' and q['issuer']=='A' and q['mode']=='bare' and q['trainable']=='human'
    assert q['expires']==v['expires'] and q['lock']==valid() and q['source']==additions_here()
    assert q['prior'][H]==sha(Q/('stability.json' if H=='A' else 'wave.json'))
    assert q['exchange']=={n:manifest(n) for n in (SAFETY,FORCE)}
def bring():
    permission()
    for n in (SAFETY,FORCE):
        incoming=ROOT/'exchange/contact'/n;dest=OUT/'candidates'/('import-'+n if n[6]!=H else n)
        dest.mkdir(exist_ok=True)
        for k in FILES[:-1]:
            if not (dest/k).exists():os.link(incoming/k,dest/k)
            assert sha(incoming/k)==sha(dest/k)
        ck=load_ck(torchlib(),dest/'latest.pt')
        assert ck['input_lock']==valid() and ck['step']==read(dest/'trained.json')['steps']
        for a,b in zip(ck['actor'].values(),weights(dest/'latest.npz'),strict=True):np.testing.assert_array_equal(a.numpy(),b)
        put(OUT/'imports'/('contact-'+n+'.json'),dict(arm=n[6],digest=manifest(n),recounted_steps=0))
def propose(ticket,step,rows):
    permission();v=verify()
    base,front,stall,_=s.analysis(rows,step)
    j=sum(r['change'].startswith('restricted_contact_') for r in rows)
    rollback=stall>=3 and stall%3==0
    def foreign(name):return name if name[6]==H else 'import-'+name
    eligible=[r for r in rows if r['score']['ratio'] and r['score']['strict']>=16 and r['score']['hard']<=4]
    safe=[r for r in eligible if r['score']['hard']==0 and r['score']['strict']>=20]
    def rank(r):
        t=r['score'];a=t['ratio']
        return 1.6*a[3]+.75*a[1]+.22*a[4]+.15*a[6]+.045*(24-t['strict'])+.07*t['hard']
    src=front['balanced']
    if not rollback:
        if j%6==0:src=foreign(SAFETY if H=='A' else FORCE)
        elif j%6==1:src=foreign(FORCE if H=='A' else SAFETY)
        elif j%6==2:src=min(safe,key=rank)['candidate'] if safe else foreign(SAFETY)
        elif j%6==3:src=foreign(SAFETY)
        elif eligible:src=min(eligible,key=rank)['candidate']
    p=OUT/'candidates'/src;old=read(p/'config.json')
    parent=next((r for r in rows if r['candidate']==src),None)
    if parent is None:parent=read(ROOT/'exchange/contact'/src.removeprefix('import-')/'full/result.json')
    assert sha(p/'latest.npz')==parent['sha']
    args={k:old[k] for k in ['lr_h','kl_stop','mix','reward','onset_weight','aux','bc_steps','keep','bc_lr','rom','speed','fall','lateral_velocity']}
    seed=1142056+2*step+int(H=='B')
    c=fit.spec_for(p/'latest.npz',v,j+int(H=='B'),seed)
    cfg=proposal('R1_recovery' if H=='A' else 'R2_gait','bare','gait',seed,p/'latest.pt',v['legal'],v['hard'],'restricted_contact_'+c['focus'],
        'bound the whole-stride correction by its predicted change to muscle excitations and independent 15 s training checks',**args)
    cfg.update(stride=c,stride_ticket=sha(Q/'stride.json'),intervention=old.get('intervention',{}),contact=sha(Q/'contact-fit.json'))
    if H=='A':
        cfg.update(practice=old.get('practice',source.pattern(j)),approval=sha(Q/'stability.json'))
    return dict(config=cfg,teacher=None,parent=src,leaders=front,metrics=classify(parent),stall=stall,rollback=rollback)
def signature_new():
    original=source.signature_practice() if H!='B' else source.signature_wave()
    return {**original,**additions_here()}
def configure():
    enable()
    if H!='B':
        ppo.Lane=source.Practice
        block.PPO=Combined
    s.recipe=propose;opt.optimize=fit.search
    ppo.signature=signature_new;block.signature=signature_new
    for fn in (fit.wf.packet,fit._original_sweep,ppo.rollout):fit.ForkingPickler.dumps(fn)
def start():
    permission();marker=Q/'handoff.json'
    with lock(WORK/'contact-fit.lock'):
        msg=dict(scope='A1-R',issuer='A',action='restrained contact learning',approved=False,ticket=sha(Q/'contact-fit.json'))
        if (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():return
        if running('supervisor') and not marker.exists():
            with open(marker,'x') as f:f.write(jsonstr(msg))
            launch('handover_audit',[],'handover-audit')
        while any(running(t) for t in ['stability','wave','stride','ppo','supervisor','observer']):
            check();time.sleep(4)
        if marker.exists():
            if read(marker)!=msg or (OUT/'approved-bare.json').exists():return
            os.replace(marker,LOG/f'maintenance-{int(time.time())}.json')
        if (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():return
        with lock(WORK/'stride.lock'):
            bring();s.install=configure
            if (Q/'observer.json').exists():launch('extended_observer',[],'extended-observer')
            s.start()
def restore_contact():
    if (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():
        from resume_human import resume_human
        return resume_human()
    if (ROOT/'STOPPED_AFTER_A1R').exists():raise SystemExit(3)
    if (ROOT/'STOP').exists():
        assert read(ROOT/'STOP')['scope']=='A1-R'
        os.replace(ROOT/'STOP',LOG/f'pause-{time.time_ns()}.json')
    permission()
    if running('contact-fit') or running('ppo') or running('supervisor'):return []
    return [launch('contact_run',[],'contact-fit')]
if __name__=='__main__':
    if sys.argv[1:]==['issue']:grant()
    elif not sys.argv[1:]:start()
    elif sys.argv[1:]==['--resume','--stop-after','A1-R']:
        with lock(WORK/'resume.lock'):print(restore_contact())
    else:raise SystemExit(2)
