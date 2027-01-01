"""Count the dictionary rows returned by file-backed sweeps. Resume saved searches without resampling them."""
from host_gate import require_worker
require_worker()
from joint_study import *
import joint_run as entry
from tasks import OUT,Q,LOG
def totals(proof):
    assert len(proof)==18 and len({r['i'] for r in proof})==18
    assert all(isinstance(r,dict) and r['split']=='train' and r['limit']==1110 and r['nsub']>0 and r['steps']>0 for r in proof)
    return sum(r['nsub'] for r in proof),sum(r['steps'] for r in proof)
def verified_sweep(job):
    i,n,w,where=job;f=Path(where)
    if f.exists() and f.with_suffix('.json').exists():
        r=read(f.with_suffix('.json'))
        assert not f.is_symlink() and r['archive']==sha(f) and r['i']==i and r['limit']==n and r['split']=='train'
        assert r['hash']==arr(bank('train')['state'][i])
        with np.load(f,allow_pickle=False) as data:
            assert arr(data['action'])==r['trace'] and len(data['action'])==r['steps']
        return r
    return serialize_sweep(job)
def optimization(folder,path,c):
    require_worker()
    validate(c);check()
    assert sha(path)==c['parent']
    dest=folder/'search';dest.mkdir(exist_ok=True,parents=True)
    out=dest/'summary.json'
    if out.is_file():
        rec=read(out);assert rec['spec']==c and rec['proposal']==sha(dest/'initial.npz')
        return rec
    w=weights(path);ref=templates();start=time.time();cpu=measure()[0];ns=ctrl=0
    train=c['normal'][:-20];screen=c['normal'][-20:-10]+c['hard'][:4];hold=c['normal'][-10:]+c['hard'][4:]
    assert len(set(train+screen+hold))==89 and len(screen)==14 and len(hold)==18
    v=read('queue/stride.json')
    launch=v['normal'][27:45]
    build=[i for i in train if i not in launch][:20]
    assert len(build)==20 and set(launch)<=set(train) and not set(launch)&set(build)
    def beat(sub,ticks,epoch):
        nonlocal ns,ctrl
        ns+=sub;ctrl+=ticks
        if epoch is not None:put(LOG/'stride.json',dict(name=folder.name,epoch=epoch,epochs=c['epochs']+2,ticks=ctrl,physical=ns,updated=time.time()))
    zero=np.zeros(DIM)
    with concurrent.futures.ProcessPoolExecutor(8,mp_context=multiprocessing.get_context('fork'),initializer=init_worker) as workers:
        samples=list(workers.map(serialize_sweep,[(i,365,w,True) for i in build]))
        assert all(r['split']=='train' and r['hash']==arr(bank('train')['state'][i]) for i,(r,_) in zip(build,samples,strict=True))
        beat(sum(r['nsub'] for r,x in samples),sum(r['steps'] for r,x in samples),0)
        beta,fit,X=response_basis(w,[d for r,d in samples if r['ok']],c)
        M=cf.sensitivity(w,X,lambda p:apply(w,beta,p),DIM)
        assert np.linalg.eigvalsh(M).min()>0.
        f=dest/'directions.npz'
        if not f.exists():compressed(f,metric=M,coeff=beta)
        with np.load(f) as z:
            np.testing.assert_array_equal(M,z['metric']);np.testing.assert_array_equal(beta,z['coeff'])
        for a,b in zip(apply(w,beta,zero),w,strict=True):np.testing.assert_array_equal(a,b)
        raw=capture(workers,w,launch)
        assert all(s['split']=='train' and s['legal']==arr(bank('train')['state'][s['i']]) for s in raw)
        docs=[d for d in raw if d['admitted']]
        base=list(workers.map(match,[(d,w,ref,c['branch_steps']) for d in docs]))
        beat(sum(d['steps'] for d in raw)+sum(r['sub'] for r,x in base),sum(d['steps']//24 for d in raw)+sum(r['ticks'] for r,x in base),None)
        def assess(key,z,ids,n):
            rows,nsub,ticks=grid.acquire(workers,dest,key,w,beta,z,ids,n,c)
            beat(nsub,ticks,None);return rows
        rebuilt=ns
        admission=assess('admission',[zero],build,c['frames'])[0]
        anchors,ordinary=filter_inputs(docs,base,admission)
        if len(ordinary)<2:
            extras=[i for i in train if i not in build+launch]
            more=assess('reserve',[zero],extras,c['frames'])[0]
            ordinary+=[r['i'] for r,x in more if good(r)]
        assert len(ordinary)>=2 and set(q['side'] for q in anchors)=={0,1},'insufficient clean training anchors'
        keep,steps,groups=inner(workers,dest,c,w,beta,M,anchors,ordinary,ref,beat)
        assert len(groups)==11 and len(steps)==88 and all(len(v['scores'])==32 and v['best']<=v['start'] for v in steps)
        def screen_rows(key,opts,ids,n):return [grid.report(q,c) for q in assess(key,opts,ids,n)]
        probe=screen_rows('probe',keep,screen,572);beat(0,0,c['epochs']+1)
        options=[zero]
        for idx in sorted(range(1,len(keep)),key=lambda i:probe[i]['loss'])[:4]:
            options.extend([keep[idx],.76*keep[idx],.44*keep[idx]])
        values=screen_rows('validation',options,hold,1110);idx=nominations(values)
        model=apply(w,beta,options[idx])
        retained=(dest/'initial.npz').is_file()
        if retained:
            for v,q in zip(weights(dest/'initial.npz'),model,strict=True):np.testing.assert_array_equal(v,q)
        else:compressed(dest/'initial.npz',**{f'p{i}':p for i,p in enumerate(model)})
        proof=list(workers.map(verified_sweep,[(i,1110,model,str(dest/'heldout'/f'{i:02}.npz')) for i in hold]))
        for r,u in zip(proof,values[idx]['all'],strict=True):
            assert all(r[k]==u[k] for k in ('speed','drift','clearance','nsub','i','fall','hash'))
            assert r['ok']==u['ok'] or r['ok'] and u.get('detail')=='no complete exchanges on one or both sides'
        substeps,ticks=totals(proof)
        beat(substeps,ticks,c['epochs']+2)
    rec=dict(accounting=sha('src/joint_account.py'),reused_heldout=retained,rebuilt_substeps=rebuilt if retained else 0,spec=c,code=c['family'],parent=c['parent'],proposal=sha(dest/'initial.npz'),fit=fit,admitted=len(ordinary),panels=groups,epochs=steps,
             starts=launch,build=build,training=[r for r,y in base],anchors=[d['i'] for d in anchors],
             probe=screen,preliminary=probe,checked=hold,validation=values,selected=idx,physical_steps=ns,control_steps=ctrl,
             cpu_s=measure()[0]-cpu,wall=time.time()-start,ppo=False)
    put(out,rec);return rec
def approve():
    entry.permit_joint()
    return dict(scope='A1-R',issuer='A',trainable='human',stop_after='A1-R',prior=sha(Q/'joint.json'),
        inputs=valid(),accounting=sha(__file__),purpose='correct substep accounting for the 18 held-out training files')
def permit():
    ticket=approve()
    assert read(Q/'joint-account.json')==ticket
    return ticket
def signature():
    return {**entry.signature_joint(),'joint_account.py':sha(__file__)}
def resume():
    permit()
    assert not (Q/'handoff.json').exists() and not (Q/'after-bare.json').exists() and not (OUT/'approved-bare.json').exists()
    if any(entry.running(v) for v in ['supervisor','stride','joint','ppo']):raise RuntimeError('a trainer already owns this run')
    entry.setup_joint=setup_patched
    entry.begin_joint()
original_setup=entry.setup_joint
def setup_patched():
    original_setup()
    prior.optimization=optimization
    entry.ppo.signature=entry.block.signature=signature
def validate_failure():
    d=read(ROOT/'state.json')
    assert d['stage']=='BLOCKED' and d['error']=='ValueError'
    err=(ROOT/d['reason']).read_text()
    assert 'joint_study.py' in err and "for r,x in proof" in err and 'too many values to unpack' in err
    name=read(LOG/'stride.json')['name']
    folder=OUT/'candidates'/name
    assert not (folder/'latest.pt').exists() and not (folder/'search/summary.json').exists()
    assert read(folder/'config.json')['joint_ticket']==sha(Q/'joint.json')
    proof=[verified_sweep((int(p.stem),1110,None,str(p))) for p in sorted((folder/'search/heldout').glob('*.npz'))]
    assert totals(proof)==(sum(read(p)['nsub'] for p in (folder/'search/heldout').glob('*.json')),sum(read(p)['steps'] for p in (folder/'search/heldout').glob('*.json')))
    put(LOG/('resume-'+name+'.json'),dict(error=sha(ROOT/d['reason']),config=sha(folder/'config.json'),training_started=False,counts=totals(proof),at=time.time(),
             files={str(p.relative_to(folder)):sha(p) for p in (folder/'search').rglob('*') if p.is_file()},previous=read(LOG/'stride.json'),accounting=sha(__file__)))
    print(name,'verified 18 held-out traces; continuing before PPO',totals(proof))
if __name__=='__main__':
    if sys.argv[1:]==['issue']:
        assert require_worker()=='A'
        obj=approve()
        if not (Q/'joint-account.json').exists():put(Q/'joint-account.json',obj)
        permit()
    elif sys.argv[1:]==['check']:
        permit();validate_failure()
    elif sys.argv[1:]==['--resume','--stop-after','A1-R']:resume()
    else:raise SystemExit(2)
