"""Maintain a single A-side writer with ordinary-walk regression checks after each rolling recovery search."""
from host_gate import require_worker
require_worker()
import balance_run as agent
import retention
from balance_run import *
def artifact():
    return {k:sha('src/'+k) for k in ['reserve_bridge.py','retain_service.py','retention.py']}
def issue_retention():
    admitted()
    v=read(OUT/'candidates/cycle-A-00027/search/summary.json')
    a=v['validation'];assert min(r['hard']['hard'] for r in a)<a[0]['hard']['hard'] and not v['selected']
    put(Q/'retention.json',dict(issuer='A',prior=sha(Q/'recover-reserve.json'),source=artifact(),scope='A1-R',mode='bare',trainable=['human'],evidence=sha(OUT/'candidates/cycle-A-00027/search/summary.json'),at=time.time()))
def authority():
    admitted();q=read(Q/'retention.json')
    assert q['source']==artifact() and q['issuer']==H=='A' and q['scope']=='A1-R' and q['mode']=='bare' and q['trainable']==['human'] and q['prior']==sha(Q/'recover-reserve.json')
def recipe_retain(ticket,step,rows):
    authority()
    d=recipe_next(ticket,step,rows)
    c=d['config'];c['retention_ticket']=sha(Q/'retention.json')
    if c['change']=='anticipatory_reserve':
        j=sum('retention.py' in r['trained']['code'] for r in rows)
        c['stride']['attenuation']=[.4,1.,2.,4.,12.,.7][j%6]
        c['expected']+=' with a constrained residual magnitude and normal-state retention check'
    return d
def search_retain(folder,path,spec):
    authority()
    if spec['method']=='anticipatory ankle reserve':return retention.shorten(folder,path,spec)
    return agent._base_search(folder,path,spec)
def signature_retain():return {**combined(),**artifact()}
def install():
    agent.enable()
    rs.sweep=retention.stable_sweep
    opt.optimize=search_retain;s.recipe=recipe_retain
    ppo.signature=signature_retain;block.signature=signature_retain
    for fn in (rs.sweep,rs.early,opt.sweep,ppo.rollout):retention.ForkingPickler.dumps(fn)
def start_service():
    authority()
    with lock(WORK/'retain.lock'):
        marker=Q/'handoff.json'
        msg=dict(scope='A1-R',issuer='A',action='ordinary retention study',approved=False,ticket=sha(Q/'retention.json'))
        if (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():return
        if running('supervisor') and not marker.exists():
            with open(marker,'x') as f:f.write(jsonstr(msg))
        while any(running(t) for t in ['balance','stride','ppo','supervisor','observer']):
            check();time.sleep(4)
        if marker.exists():
            if read(marker)!=msg or (OUT/'approved-bare.json').exists():return
            os.replace(marker,LOG/f'maintenance-{int(time.time())}.json')
        if (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():return
        with lock(WORK/'stride.lock'):
            import_parents()
            s.install=install
            if (Q/'observer.json').exists():launch('observer',[],'observer')
            s.start()
def restore():
    if H!='A' or (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():return resume_balance()
    if (ROOT/'STOPPED_AFTER_A1R').exists():raise SystemExit(3)
    if (ROOT/'STOP').exists():
        assert read(ROOT/'STOP')['scope']=='A1-R'
        os.replace(ROOT/'STOP',LOG/f'pause-{time.time_ns()}.json')
    authority()
    if running('retain') or running('ppo') or running('supervisor'):return []
    return [launch('retain_service',[],'retain')]
if __name__=='__main__':
    if sys.argv[1:]==['issue']:issue_retention()
    elif not sys.argv[1:]:start_service()
    elif sys.argv[1:]==['--resume','--stop-after','A1-R']:
        with lock(WORK/'resume.lock'):print(restore())
    else:raise SystemExit(2)
