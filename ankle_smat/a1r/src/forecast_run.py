"""Compare on-policy precursor fitting with and without post-search action retention."""
from host_gate import require_worker
require_worker()
import retain_service as prev
from retain_service import *
import precursor as pc
def sources_here():return {k:sha('src/'+k) for k in ('precursor.py','forecast_run.py')}
def issue():
    authority();v=verify()
    p=OUT/'candidates/cycle-A-00030'
    r=read(p/'search/summary.json')
    assert r['validation'][r['selected']]['hard']['hard']==0 and read(p/'full/result.json')['score']['hard']>0
    t=Q/'forecast.json'
    assert not t.exists()
    put(t,dict(issuer='A',worker='A',mode='bare',trainable='human',stop_after='A1-R',lock=valid(),expires=v['expires'],
        evidence=sha(p/'search/summary.json'),prior=sha(Q/'retention.json'),source=sources_here(),at=time.time()))
def permit():
    authority();v=verify();q=read(Q/'forecast.json')
    assert H==q['worker']==q['issuer']=='A' and q['mode']=='bare' and q['trainable']=='human' and q['stop_after']=='A1-R'
    assert q['source']==sources_here() and q['prior']==sha(Q/'retention.json') and q['lock']==valid() and q['expires']==v['expires']
    assert sha(OUT/'candidates/cycle-A-00030/search/summary.json')==q['evidence']
def forecast_recipe(ticket,step,rows):
    permit();v=verify()
    _,front,stall,_=s.analysis(rows,step)
    revisions=[r for r in rows if r['change'] in ('forecast_ankle','forecast_retention')]
    j=len(revisions);cp={r['candidate']:r for r in rows};seed=742056+step
    rollback=stall>=3 and stall%3==0
    src=front['balanced']
    if not rollback:
        pool=[r for r in rows if r['score']['strict']>=17 and r['score']['hard']<=3 and r['score']['ratio']]
        if j%6 in (2,3) and pool:src=min(pool,key=lambda a:a['score']['ratio'][3]+.3*a['score']['ratio'][1]+.08*a['score']['hard'])['candidate']
        elif j%6==4:src=front['safest']
        elif j%6==5 and revisions:src=min(revisions,key=key)['candidate']
    folder=OUT/'candidates'/src;prior=read(folder/'config.json')
    parent=cp[src];assert sha(folder/'latest.npz')==parent['sha']
    args={k:prior[k] for k in ['lr_h','kl_stop','mix','reward','onset_weight','aux','bc_steps','keep','bc_lr','rom','speed','fall','lateral_velocity']}
    spec=pc.strategy(folder/'latest.npz',v,seed,j)
    retain=j%2==1
    c=proposal('R1_recovery','bare','gait',seed,folder/'latest.pt',v['legal'],v['hard'],'forecast_retention' if retain else 'forecast_ankle',
          'learn pre-limit changes from current parent rollouts with verified 10 s trajectory retention' if retain else 'test 60 to 120 ms future ankle excursion training labels from the current parent',**args)
    c.update(intervention=prior.get('intervention',{}),stride=spec,stride_ticket=sha(Q/'stride.json'),forecast=sha(Q/'forecast.json'),
         retention_strength=[12.,35.,80.][(j//2)%3] if retain else 0.)
    return dict(config=c,teacher=None,parent=src,leaders=front,metrics=classify(parent),stall=stall,rollback=rollback)
class ForecastPPO(Student):
    def __init__(self,c,init,folder,workers):
        super().__init__(c,init,folder,workers)
        assert c['forecast']==sha(Q/'forecast.json') and not c['recover']
        strength=c['retention_strength']
        if strength>0:
            anchor=pc.anchors(folder)
            if anchor is None:
                put(folder/'retention.json',dict(active=False,reason='no cleared 10 s training trials'))
                return
            x,y,w,coverage=anchor
            assert len(x)==len(y)==len(w) and float(w.min())>0.
            self.teacher=tuple(self.T.from_numpy(t) for t in (x,y,w*(strength/w.mean())))
            put(folder/'retention.json',dict(active=True,split='train',frames=len(x),coverage=coverage,
                reference=sha(folder/'pre_ppo.npz'),coefficient=strength,used_as_ppo=False))
    def train_batch(self):
        row=super().train_batch()
        if self.teacher is not None:
            x,y,w=self.teacher
            with self.T.no_grad():
                diff=(self.pi(x)-y).square().mean(1)
                row.update(retention_rmse=float(diff.mean().sqrt()),retention_penalty=float((w*diff).mean()))
        return row
def forecast_version():return {**signature_retain(),**sources_here()}
def configure():
    prev.install()
    opt.optimize=pc.search;s.recipe=forecast_recipe
    ppo.signature=forecast_version;block.signature=forecast_version;block.PPO=ForecastPPO
    for fn in (pc.collect_prefix,pc.reserve.early,pc.stable_sweep,ppo.rollout):pc.ForkingPickler.dumps(fn)
def service():
    permit()
    with lock(WORK/'forecast.lock'):
        marker=Q/'handoff.json'
        msg=dict(scope='A1-R',issuer='A',action='bare forecast study',approved=False,ticket=sha(Q/'forecast.json'))
        if (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():return
        if running('supervisor') and not marker.exists():
            with open(marker,'x') as f:f.write(jsonstr(msg))
        while any(running(t) for t in ['retain','balance','stride','ppo','supervisor','observer']):
            check();time.sleep(4)
        if marker.exists():
            if read(marker)!=msg or (OUT/'approved-bare.json').exists():return
            os.replace(marker,LOG/f'maintenance-{int(time.time())}.json')
        if (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():return
        with lock(WORK/'stride.lock'):
            import_parents();s.install=configure
            if (Q/'observer.json').exists():launch('observer',[],'observer')
            s.start()
def resume():
    if H!='A' or (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():return restore()
    if (ROOT/'STOPPED_AFTER_A1R').exists():raise SystemExit(3)
    if (ROOT/'STOP').exists():
        assert read(ROOT/'STOP')['scope']=='A1-R'
        os.replace(ROOT/'STOP',LOG/f'pause-{time.time_ns()}.json')
    permit()
    if running('forecast') or running('ppo') or running('supervisor'):return []
    return [launch('forecast_run',[],'forecast')]
if __name__=='__main__':
    if sys.argv[1:]==['issue']:issue()
    elif not sys.argv[1:]:service()
    elif sys.argv[1:]==['--resume','--stop-after','A1-R']:
        with lock(WORK/'resume.lock'):print(resume())
    else:raise SystemExit(2)
