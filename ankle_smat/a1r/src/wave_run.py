"""Run the signed full-stride experiment on B following the three cadence comparisons."""
from host_gate import require_worker
require_worker()
import tempo_run as prior
from tempo_run import *
import wave_fit as wave
def wave_source():
    return {k:sha('src/'+k) for k in ('wave_fit.py','wave_run.py')}
def wave_approval():
    assert H=='A'
    v=verify();p=read(Q/'tempo.json')
    assert p['issuer']=='A' and p['worker']=='B' and p['source']==addenda()
    assert not (Q/'wave.json').exists()
    put(Q/'wave.json',dict(issuer='A',worker='B',lock=valid(),stop_after='A1-R',mode='bare',trainable='human',
        prior=sha(Q/'tempo.json'),expires=v['expires'],source=wave_source(),at=time.time(),minimum_previous=3))
def permit_wave():
    authorized()
    q=read(Q/'wave.json');v=verify()
    assert q['issuer']=='A' and q['worker']==H=='B' and q['lock']==valid() and q['stop_after']=='A1-R' and q['expires']==v['expires']
    assert q['trainable']=='human' and q['mode']=='bare' and q['source']==wave_source() and q['prior']==sha(Q/'tempo.json')
    return q
def weighted(r):
    t=r['score'];z=t['ratio']
    return 1.7*z[3]+.44*z[1]+.2*z[4]+.1*z[6]+.055*t['hard']+.05*(24-t['strict'])
def propose_wave(ticket,step,rows):
    grant=permit_wave();v=verify()
    _,front,stall,_=s.analysis(rows,step);k=sum(r['change']=='signed_stride' for r in rows)
    if sum(r['change']=='covariance_stride' for r in rows)<grant['minimum_previous']:
        return prior.propose(ticket,step,rows)
    d={r['candidate']:r for r in rows}
    rollback=stall>=3 and stall%3==0
    src=front['balanced']
    if not rollback:
        eligible=[r for r in rows if r['score']['strict']>=15 and r['score']['ratio'] and r['score']['hard']<=4]
        if k==0 or k%6==4:src='import-'+parents[0]
        elif k%6==5:src=front['safest']
        elif k%6==3:src='import-'+parents[1]
        elif eligible:src=min(eligible,key=weighted)['candidate']
    folder=OUT/'candidates'/src
    base=d[src] if src in d else read(ROOT/'exchange/tempo'/src.removeprefix('import-')/'full/result.json')
    assert base['sha']==sha(folder/'latest.npz')
    old=read(folder/'config.json')
    args={key:old[key] for key in ['lr_h','kl_stop','mix','reward','onset_weight','aux','bc_steps','keep','bc_lr','rom','speed','fall','lateral_velocity']}
    seed=842056+step
    cfg=wave.proposal_config(folder/'latest.npz',v,k,seed)
    c=proposal('R2_gait','bare','gait',seed,folder/'latest.pt',v['legal'],v['hard'],'signed_stride',
              'use the signed left and right phase errors to propose damped knee and force corrections before new on-policy sampling',**args)
    c.update(intervention=old.get('intervention',{}),stride=cfg,stride_ticket=sha(Q/'stride.json'),tempo=sha(Q/'tempo.json'),wave=sha(Q/'wave.json'))
    return dict(config=c,teacher=None,parent=src,leaders=front,metrics=classify(base),stall=stall,rollback=rollback)
def signature_wave():return {**prior.version(),**wave_source()}
def solve(folder,path,spec):
    permit_wave()
    if spec['method']=='paired covariance':return tempo.search(folder,path,spec)
    return wave.search(folder,path,spec)
def enable_wave():
    prior.configure();opt.optimize=solve;s.recipe=propose_wave
    ppo.signature=signature_wave;block.signature=signature_wave
    for fn in (wave.packet,wave._original_sweep,ppo.rollout):tempo.ForkingPickler.dumps(fn)
def start_wave():
    grant=permit_wave();marker=Q/'handoff.json'
    with lock(WORK/'wave.lock'):
        msg=dict(issuer='A',approved=False,scope='A1-R',ticket=sha(Q/'wave.json'),action='signed stride errors')
        if (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():return
        # Wait in the background until the final scheduled comparison is underway.
        while running('tempo') and running('supervisor') and not marker.exists():
            check()
            done=sum(r['change']=='covariance_stride' for r in registry(2))
            if done>=grant['minimum_previous']-1:break
            time.sleep(35)
        if running('supervisor') and not marker.exists():
            with open(marker,'x') as f:f.write(jsonstr(msg))
        while any(running(k) for k in ['tempo','stride','ppo','observer','supervisor']):
            check();time.sleep(4)
        if marker.exists():
            if read(marker)!=msg or (OUT/'approved-bare.json').exists():return
            os.replace(marker,LOG/f'maintenance-{int(time.time())}.json')
        if (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():return
        with lock(WORK/'stride.lock'):
            prepare();s.install=enable_wave
            if (Q/'observer.json').exists():launch('observer',[],'observer')
            s.start()
def resume_wave():
    if H!='B' or (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():return resume_b()
    if (ROOT/'STOPPED_AFTER_A1R').exists():raise SystemExit(3)
    if (ROOT/'STOP').exists():
        assert read(ROOT/'STOP')['scope']=='A1-R'
        os.replace(ROOT/'STOP',LOG/f'pause-{time.time_ns()}.json')
    permit_wave()
    if running('wave'):return []
    if running('tempo') and read(ROOT/'state.json').get('stage')=='BLOCKED':return []
    return [launch('wave_run',[],'wave')]
if __name__=='__main__':
    if sys.argv[1:]==['issue']:wave_approval()
    elif not sys.argv[1:]:start_wave()
    elif sys.argv[1:]==['--resume','--stop-after','A1-R']:
        with lock(WORK/'resume.lock'):print(resume_wave())
    else:raise SystemExit(2)
