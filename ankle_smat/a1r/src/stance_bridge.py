"""Keep the stance reward numeric and store the grant digest under a distinct key."""
from host_gate import require_worker
require_worker()
from stance_run import *
import stance_run as origin
from numbers import Real
import shutil
def extras():return {'stance_bridge.py':sha('src/stance_bridge.py')}
def grant():
    permit_stance()
    p=Q/'sustained.json';v=verify()
    assert H=='A' and not p.exists()
    put(p,dict(issuer='A',scope='A1-R',stop_after='A1-R',roles=['A','B'],mode='bare',trainable='human',source=extras(),
               lock=valid(),expires=v['expires'],at=time.time(),prior=sha(Q/'stance.json')))
def permit_fixed():
    permit_stance();q=read(Q/'sustained.json')
    assert q['scope']==q['stop_after']=='A1-R' and q['issuer']=='A' and q['mode']=='bare' and q['trainable']=='human' and H in q['roles']
    assert q['lock']==valid() and q['expires']==verify()['expires'] and q['prior']==sha(Q/'stance.json') and q['source']==extras()
def numeric(c,digest,fix):
    if isinstance(c.get('stance'),Real):
        assert c['stance']==W['base_reward_weights']['stance'] and c.get('stance_ticket')==digest
        return dict(c,sustained=fix)
    assert c['mode']=='bare' and c['change'].startswith('stance_') and c['stance']==digest and len(digest)==64
    weights={k:v for k,v in W['base_reward_weights'].items() if not k.startswith('exo') and k!='saturation'}
    out=dict(c,stance=weights['stance'],stance_ticket=digest,sustained=fix)
    assert all(isinstance(out[k],Real) and np.isfinite(out[k]) for k in weights)
    return out
def corrected(c):return numeric(c,sha(Q/'stance.json'),sha(Q/'sustained.json'))
def recipe_fixed(ticket,step,rows):
    permit_fixed()
    d=recipe_stance(ticket,step,rows)
    return dict(d,config=corrected(d['config']))
def signature_fixed():return {**signature_stance(),**extras()}
def install_fixed():
    setup_stance();s.recipe=recipe_fixed
    ppo.signature=block.signature=signature_fixed
def migrate():
    permit_fixed()
    assert not running('supervisor') and not running('ppo')
    for p in sorted((OUT/'decisions').glob(f'cycle-{H}-*.json')):
        if (OUT/'registry'/p.name).exists():continue
        d=read(p);c=d['config']
        if not c['change'].startswith('stance_') or isinstance(c.get('stance'),Real):continue
        corrected0=corrected(c)
        folder=OUT/'candidates'/p.stem
        assert not any((folder/f).exists() for f in ['latest.pt','history.json','trained.json','full'])
        issue=folder/'incident-before-ppo';issue.mkdir(exist_ok=True,parents=True)
        if not (issue/'decision.json').exists():shutil.copy2(p,issue/'decision.json')
        assert read(issue/'decision.json')==d
        cfg=folder/'config.json'
        summary=folder/'search/summary.json'
        if summary.exists():
            a=read(summary)
            assert a['spec']==c['stride'] and a['proposal']==sha(summary.with_name('initial.npz'))
        error=None
        try:c['stance']*np.float64(1.)
        except TypeError as e:error=str(e)
        assert error and corrected0['stance']*np.float64(1.)==W['base_reward_weights']['stance']
        for filename in ['config.json','pre_ppo.pt','pre_ppo.sha.json','pre_ppo.npz','initialization.json']:
            src=folder/filename;dst=issue/filename
            if src.exists() and not dst.exists():shutil.copy2(src,dst)
        if cfg.exists():assert read(issue/'config.json')==c and read(cfg) in (c,corrected0)
        for f in LOG.glob('supervisor-error-*.log'):
            if 'sequence by non-int' in f.read_text():shutil.copy2(f,issue/f.name)
        report=dict(problem='stance digest collided with reward',observed=error,steps_completed=0,uncommitted='partial parallel rollout, exact substeps unavailable',
                  recycled_search=sha(summary) if summary.exists() else None,weight=corrected0['stance'],origin=sha(issue/'decision.json'),repair=extras(),at=time.time())
        put(issue/'replay.json',report)
        put(cfg,corrected0);put(p,dict(d,config=corrected0))
        print('repaired before PPO',p.stem,report['recycled_search'],flush=True)
def begin():
    permit_fixed();check()
    with lock(WORK/'sustained.lock'):
        if (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():return
        marker=Q/'handoff.json'
        msg=dict(scope='A1-R',issuer='A',approved=False,action='separate stance reward from grant',ticket=sha(Q/'sustained.json'))
        if marker.exists():
            d=read(marker)
            if d!=msg:
                assert d['ticket']==sha(Q/'stance.json') and d['approved'] is False and d['issuer']=='A'
                put(LOG/'prior-stance-marker.json',d);put(marker,msg)
        elif running('supervisor') or running('stance'):
            put(marker,msg)
        while any(running(k) for k in ['stance','pulses','axes','stride','supervisor','ppo','observer','transition-audit']):
            check();time.sleep(2)
        if (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():return
        if marker.exists():
            assert read(marker)==msg
            os.replace(marker,LOG/f'maintenance-{int(time.time())}.json')
        migrate()
        origin.setup_stance=install_fixed
        begin_stance()
def restart_fixed():
    if (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():return prior.restore_contact()
    if (ROOT/'STOPPED_AFTER_A1R').exists():raise SystemExit(3)
    if (ROOT/'STOP').exists():
        assert read(ROOT/'STOP')['scope']=='A1-R'
        os.replace(ROOT/'STOP',LOG/f'pause-{time.time_ns()}.json')
    permit_fixed()
    if running('sustained'):return []
    return [launch('stance_bridge',[],'sustained')]
if __name__=='__main__':
    if sys.argv[1:]==['issue']:grant()
    elif not sys.argv[1:]:begin()
    elif sys.argv[1:]==['--resume','--stop-after','A1-R']:
        with lock(WORK/'resume.lock'):print(restart_fixed())
    else:raise SystemExit(2)
