"""A-only, human-only alternation between anticipatory recovery and load response."""
from host_gate import require_worker
require_worker()
import response_run as v4
from response_run import *
import reserve as rs
from local import launch
def sources():
    return {k:sha('src/'+k) for k in ['reserve.py','balance_run.py']}
def issue_balance():
    q=check_grant()
    assert H=='A' and not (Q/'reserve.json').exists()
    put(Q/'reserve.json',dict(issuer='A',scope='A1-R',mode='bare',allowed=['human'],source=sources(),prior=sha(Q/'response.json'),
        expires=q['expires'],lock=valid(),time=time.time(),evidence=sha(OUT/'R1_audit/summary.json')))
def admitted():
    q=read(Q/'reserve.json');v=check_grant()
    assert q['issuer']==H=='A' and q['scope']=='A1-R' and q['mode']=='bare' and q['allowed']==['human']
    assert q['source']==sources() and q['lock']==valid() and q['prior']==sha(Q/'response.json') and q['expires']==v['expires']
    assert q['evidence']==sha(OUT/'R1_audit/summary.json')
def combined():return {**v4.response_signature(),**sources()}
_base_search=opt.optimize
def optimize(folder,path,spec):
    admitted()
    if spec['method']=='anticipatory ankle reserve':return rs.search(folder,path,spec)
    return _base_search(folder,path,spec)
def recipe_next(ticket,step,rows):
    admitted();v=verify()
    d=v4.proposal_response(ticket,step,rows)
    by_name={r['candidate']:r for r in rows}
    j=sum(r['change']=='anticipatory_reserve' for r in rows)
    cnt=sum(bool(r['trained']['code'].get('reserve.py')) for r in rows)
    if cnt%3==1:
        d['config']['reserve_ticket']=sha(Q/'reserve.json')
        return d
    src=d['leaders']['balanced']
    if not d['rollback']:
        if j%4==0:src='import-cycle-B-00007'
        elif j%4==1:
            pool=[r for r in rows if r['score']['strict']>=16 and r['score']['hard']<=4 and r['score']['ratio']]
            if pool:src=min(pool,key=lambda r:r['score']['ratio'][3])['candidate']
        elif j%4==2:
            pool=[r for r in rows if r['change']=='anticipatory_reserve' and r['score']['strict']>=16]
            if pool:src=min(pool,key=key)['candidate']
        elif j%4==3:src=d['leaders']['safest']
    folder=OUT/'candidates'/src;prior=read(folder/'config.json')
    base=by_name.get(src) or read(ROOT/'exchange/stride'/src.removeprefix('import-')/'full/result.json')
    args={k:prior[k] for k in ['lr_h','kl_stop','mix','reward','onset_weight','aux','bc_steps','keep','bc_lr','rom','speed','fall','lateral_velocity']}
    seed=542056+step
    spec=rs.plan_reserve(folder/'latest.npz',v,seed,j)
    c=proposal('R1_recovery','bare','gait',seed,folder/'latest.pt',v['legal'],v['hard'],'anticipatory_reserve',
        'test output directions fitted from early training-bank ankle velocity and excursion risk while retaining ordinary gait',**args)
    c.update(intervention=prior.get('intervention',{}),stride=spec,stride_ticket=sha(Q/'stride.json'),response=sha(Q/'response.json'),reserve_ticket=sha(Q/'reserve.json'))
    d.update(config=c,parent=src,metrics=classify(base))
    return d
def enable():
    v4.enable_response()
    opt.optimize=optimize;s.recipe=recipe_next;ppo.signature=combined;block.signature=combined
def begin():
    admitted()
    with lock(WORK/'balance.lock'):
        marker=Q/'handoff.json'
        hold=dict(scope='A1-R',action='bare recovery study',issuer='A',ticket=sha(Q/'reserve.json'),approved=False)
        if (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():return
        if running('supervisor') and not marker.exists():
            with open(marker,'x') as f:f.write(jsonstr(hold))
        while any(running(tag) for tag in ('response','stride','supervisor','ppo','observer')):
            check();time.sleep(4)
        if marker.exists():
            if read(marker)!=hold or (OUT/'approved-bare.json').exists():return
            os.replace(marker,LOG/f'maintenance-{int(time.time())}.json')
        if (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():return
        with lock(WORK/'stride.lock'):
            import_parents();s.install=enable
            if (Q/'observer.json').exists():launch('observer',[],'observer')
            s.start()
def resume_balance():
    from restore_response import run_same_arm
    if H!='A' or not (Q/'reserve.json').exists() or (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():return run_same_arm()
    if (ROOT/'STOPPED_AFTER_A1R').exists():raise SystemExit(3)
    if (ROOT/'STOP').exists():
        assert read(ROOT/'STOP')['scope']=='A1-R'
        os.replace(ROOT/'STOP',LOG/f'pause-{time.time_ns()}.json')
    admitted()
    if running('balance'):return []
    return [launch('balance_run',[],'balance-run')]
if __name__=='__main__':
    if sys.argv[1:]==['issue']:issue_balance()
    elif not sys.argv[1:]:begin()
    elif sys.argv[1:]==['--resume','--stop-after','A1-R']:
        with lock(WORK/'resume.lock'):print(resume_balance())
    else:raise SystemExit(2)
