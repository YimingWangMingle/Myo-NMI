"""Use coordination authority on A to compare loading and startup interventions at a clean block boundary."""
from host_gate import require_worker
require_worker()
from stride_run import *
import stride_run as v3
import load_response as lr
import json,shutil
def assets():
    return {k:sha('src/'+k) for k in ['response_run.py','load_response.py','moments.py']}
def receipt(name):
    assert name in ('cycle-B-00004','cycle-B-00005','cycle-B-00007')
    p=ROOT/'exchange/stride'/name
    tr=read(p/'trained.json');res=read(p/'full/result.json')
    assert tr['candidate']==res['candidate']==name and tr['role']==res['host']=='B'
    assert sha(p/'latest.npz')==tr['model']==res['sha']==res['score']['policy']
    assert sha(p/'latest.pt')==tr['snapshot']==read(p/'latest.sha.json')['digest']
    assert sha(p/'config.json')==res['config'] and read(p/'config.json')['lock']==sha('inputs.lock.json')
    assert res['score']['n']==24 and res['score']['mode']=='bare' and not res['score']['passed']
    return {k:sha(p/k) for k in ('latest.npz','latest.pt','latest.sha.json','config.json','trained.json','full/result.json')}
def check_grant():
    assert H=='A'
    q=read(Q/'response.json');v=verify()
    assert q['lock']==valid() and q['stage']=='R1_R2' and q['authority']==sha(Q/'stride.json') and q['expires']==v['expires']
    assert q['sources']==assets() and q['issuer']=='A' and q['trainable']==['human'] and q['conditions']==['bare']
    assert q['imports']=={k:receipt(k) for k in q['imports']}
    return q
def grant_response():
    assert H=='A' and not (Q/'response.json').exists()
    v=verify()
    refs={k:receipt(k) for k in ['cycle-B-00004','cycle-B-00005','cycle-B-00007']}
    assert read(ROOT/'exchange/stride/cycle-B-00007/full/result.json')['score']['strict']==22
    put(Q/'response.json',dict(issuer='A',stage='R1_R2',authority=sha(Q/'stride.json'),sources=assets(),lock=valid(),expires=v['expires'],
        trainable=['human'],conditions=['bare'],imports=refs,clock=time.time()))
def import_parents():
    q=check_grant()
    for k,files in q['imports'].items():
        src=ROOT/'exchange/stride'/k;dst=OUT/'candidates'/('import-'+k)
        for name,digest in files.items():
            if name=='full/result.json':continue
            dst.mkdir(exist_ok=True,parents=True)
            if not (dst/name).exists():os.link(src/name,dst/name)
            assert digest==sha(dst/name)
        ck=load_ck(torchlib(),dst/'latest.pt')
        assert ck['input_lock']==valid() and ck['config']['mode']=='bare' and ck['step']==read(dst/'trained.json')['steps']
        for x,y in zip(ck['actor'].values(),weights(dst/'latest.npz'),strict=True):np.testing.assert_array_equal(x.numpy(),y)
        put(OUT/'imports'/(k+'.json'),dict(source='B',record=read(src/'full/result.json'),recounted_steps=0,files=files))
def response_signature():return {**v3.signature(),**assets()}
def risk_spec(p,seed,v,trial):
    spec=lr.settings(seed,p,v,trial)
    normals=spec['normal'];hard=spec['hard']
    # Put difficult training starts in the optimization batch without changing the six normal
    # and two difficult starts held out inside this experiment. Evaluation data never enter.
    normal=normals[:8]+hard[:-2]+normals[-6:]
    spec.update(normal=normal,hard=hard[-2:],replicas=6,epochs=11,horizon=220,scale=.16,method='recovery and load response')
    return spec
def proposal_response(ticket,step,rows):
    q=check_grant();v=verify()
    _,front,stall,_=s.analysis(rows,step)
    index={r['candidate']:r for r in rows};cfg={k:read(OUT/'candidates'/k/'config.json') for k in index}
    current=[r for r in rows if cfg[r['candidate']].get('response')]
    j=len(current);seed=442056+step
    base=index[front['balanced']];name=base['candidate']
    rollback=stall>=3 and stall%3==0
    if not rollback:
        if j==0 or j%7==5:name='import-cycle-B-00007'
        elif j==1 or j%7==4:name='import-cycle-B-00005'
        elif j%7==3:name='import-cycle-B-00004'
        else:
            pool=[r for r in rows if r['score']['strict']>=15 and r['score']['hard']<=3 and r['score']['ratio']]
            if pool:
                def priority(r):
                    z=r['score'];a=z['ratio']
                    return a[3]+.34*a[1]+.05*a[4]+.04*(24-z['strict'])+.08*z['hard']
                name=min(pool,key=priority)['candidate']
    f=OUT/'candidates'/name
    base=index[name] if name in index else read(ROOT/'exchange/stride'/name.removeprefix('import-')/'full/result.json')
    assert base['sha']==sha(f/'latest.npz')
    prior=read(f/'config.json');args={k:prior[k] for k in ['lr_h','kl_stop','mix','reward','onset_weight','aux','bc_steps','keep','bc_lr','rom','speed','fall','lateral_velocity']}
    intervention=prior.get('intervention',{})
    focus=j%5 in (2,4) or j%7==5
    control=risk_spec if focus else lr.settings
    spec=control(f/'latest.npz',seed,v,j) if focus else control(seed,f/'latest.npz',v,j)
    change='recovery_response' if focus else 'load_response'
    effect='fit landing muscle preactivation directions and test recovery on difficult training states' if focus else 'reduce early stance knee locking by testing projected rectus femoris and vasti preactivation changes'
    c=proposal('R1_recovery','bare','gait',seed,f/'latest.pt',v['legal'],v['hard'],change,effect,**args)
    c.update(intervention=intervention,stride=spec,stride_ticket=sha(Q/'stride.json'),response=sha(Q/'response.json'))
    return dict(config=c,parent=name,teacher=None,leaders=front,metrics=classify(base),stall=stall,rollback=rollback)
def enable_response():
    v3.enable();lr.use()
    s.recipe=proposal_response;ppo.signature=response_signature;block.signature=response_signature
def release():
    check_grant()
    with lock(WORK/'response.lock'):
        marker=Q/'handoff.json'
        message=dict(scope='A1-R',action='bare response upgrade',issuer='A',ticket=sha(Q/'response.json'),approved=False)
        if (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():return
        if running('supervisor') and not marker.exists():
            with open(marker,'x') as file:file.write(jsonstr(message))
        while any(running(tag) for tag in ('stride','supervisor','ppo','observer')):
            check();time.sleep(4)
        if marker.exists():
            if read(marker)!=message or (OUT/'approved-bare.json').exists():return
            os.replace(marker,LOG/f'maintenance-{int(time.time())}.json')
        if (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():return
        with lock(WORK/'stride.lock'):
            # Do not count a foreign parent a second time or treat its report as an A-host validation.
            import_parents()
            s.install=enable_response
            if (Q/'observer.json').exists():
                from local import launch
                launch('observer',[],'observer')
            s.start()
if __name__=='__main__':
    if sys.argv[1:]==['issue']:grant_response();import_parents()
    elif not sys.argv[1:]:release()
    else:raise SystemExit(2)
