"""A-authorized B-side population update. Frozen foreign parents are not new evaluation records."""
from host_gate import require_worker
require_worker()
import stride_run as previous
from stride_run import *
import tempo
from local import launch
parents=['cycle-A-00026','cycle-A-00028','cycle-A-00024']
def addenda():return {n:sha('src/'+n) for n in ('tempo.py','tempo_run.py','load_response.py')}
def archive(path):
    return {n:sha(path/n) for n in ('trained.json','latest.pt','latest.npz','latest.sha.json','config.json','full/result.json')}
def issue_tempo():
    assert H=='A'
    v=verify()
    records={n:archive(OUT/'candidates'/n) for n in parents}
    assert not (Q/'tempo.json').exists()
    put(Q/'tempo.json',dict(issuer=H,worker='B',imports=records,source=addenda(),mode='bare',trainable='human',prior=sha(Q/'stride.json'),expires=v['expires'],at=time.time()))
def authorized():
    assert H=='B'
    v=verify();q=read(Q/'tempo.json')
    assert q['issuer']=='A' and q['worker']=='B' and q['mode']=='bare' and q['trainable']=='human'
    assert q['prior']==sha(Q/'stride.json') and q['source']==addenda() and q['expires']==v['expires']
    assert all(archive(ROOT/'exchange/tempo'/n)==q['imports'][n] for n in parents)
def prepare():
    authorized()
    for name in parents:
        src=ROOT/'exchange/tempo'/name;dst=OUT/'candidates'/('import-'+name);dst.mkdir(exist_ok=True)
        t=read(src/'trained.json');r=read(src/'full/result.json')
        assert t['candidate']==r['candidate']==name and t['role']==r['host']=='A'
        assert r['score']['mode']=='bare' and r['score']['n']==24 and r['sha']==sha(src/'latest.npz')==t['model']
        assert t['snapshot']==sha(src/'latest.pt')==read(src/'latest.sha.json')['digest']
        ck=load_ck(torchlib(),src/'latest.pt');assert ck['input_lock']==valid() and ck['step']==t['steps']
        for a,b in zip(ck['actor'].values(),weights(src/'latest.npz'),strict=True):np.testing.assert_array_equal(a.numpy(),b)
        for k in ('latest.pt','latest.npz','latest.sha.json','trained.json','config.json'):
            if not (dst/k).exists():os.link(src/k,dst/k)
            assert sha(dst/k)==sha(src/k)
        put(OUT/'imports'/(name+'.json'),dict(source='A',record=r,recounted_steps=0,files=archive(src)))
def propose(ticket,step,rows):
    authorized();v=verify()
    _,front,stall,_=s.analysis(rows,step);j=sum(r['change']=='covariance_stride' for r in rows)
    rollback=stall>=3 and stall%3==0
    d={r['candidate']:r for r in rows}
    key0=front['balanced']
    if not rollback:
        if j in (0,1,2):key0='import-'+parents[j]
        elif j%6 in (0,3):key0='import-'+parents[(j//3)%3]
        elif j%6==4:key0=front['stable']
        else:
            eligible=[r for r in rows if r['score']['strict']>=15 and r['score']['hard']<=3 and r['score']['ratio']]
            def combined(r):
                t=r['score'];x=t['ratio']
                return 1.45*x[3]+.55*x[1]+.25*x[4]+.13*x[6]+.06*t['hard']+.045*(24-t['strict'])
            if eligible:key0=min(eligible,key=combined)['candidate']
    folder=OUT/'candidates'/key0
    baseline=d[key0] if key0 in d else read(ROOT/'exchange/tempo'/key0.removeprefix('import-')/'full/result.json')
    prior=read(folder/'config.json')
    args={k:prior[k] for k in ['lr_h','kl_stop','mix','reward','onset_weight','aux','bc_steps','keep','bc_lr','rom','speed','fall','lateral_velocity']}
    seed=642056+step
    spec=tempo.specification(folder/'latest.npz',v,j,seed)
    c=proposal('R2_gait','bare','gait',seed,folder/'latest.pt',v['legal'],v['hard'],'covariance_stride','retain gains in load acceptance while recovering cadence through correlated changes to muscle commands',**args)
    c.update(intervention=prior.get('intervention',{}),stride=spec,stride_ticket=sha(Q/'stride.json'),tempo=sha(Q/'tempo.json'))
    return dict(config=c,teacher=None,parent=key0,leaders=front,metrics=classify(baseline),stall=stall,rollback=rollback)
def version():return {**previous.signature(),**addenda()}
def configure():
    previous.enable();s.recipe=propose
    opt.optimize=tempo.search
    ppo.signature=version;block.signature=version
    for f in (tempo.sweep,tempo.response_sweep,ppo.rollout):tempo.ForkingPickler.dumps(f)
def service():
    authorized();hold=Q/'handoff.json'
    with lock(WORK/'tempo.lock'):
        msg=dict(issuer='A',scope='A1-R',approved=False,ticket=sha(Q/'tempo.json'),action='bare cadence study')
        if (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():return
        if running('supervisor') and not hold.exists():
            with open(hold,'x') as f:f.write(jsonstr(msg))
        while any(running(k) for k in ('stride','ppo','observer','supervisor')):
            check();time.sleep(4)
        if hold.exists():
            if read(hold)!=msg or (OUT/'approved-bare.json').exists():return
            os.replace(hold,LOG/f'maintenance-{int(time.time())}.json')
        if (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():return
        with lock(WORK/'stride.lock'):
            prepare();s.install=configure
            if (Q/'observer.json').exists():launch('observer',[],'observer')
            s.start()
def resume_b():
    if (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():
        from resume_human import resume_human
        return resume_human()
    if (ROOT/'STOPPED_AFTER_A1R').exists():raise SystemExit(3)
    if (ROOT/'STOP').exists():
        assert read(ROOT/'STOP')['scope']=='A1-R'
        os.replace(ROOT/'STOP',LOG/f'pause-{time.time_ns()}.json')
    authorized()
    if running('tempo') or running('ppo') or running('supervisor'):return []
    return [launch('tempo_run',[],'tempo')]
if __name__=='__main__':
    if sys.argv[1:]==['issue']:issue_tempo()
    elif not sys.argv[1:]:service()
    elif sys.argv[1:]==['--resume','--stop-after','A1-R']:
        with lock(WORK/'resume.lock'):print(resume_b())
    else:raise SystemExit(2)
