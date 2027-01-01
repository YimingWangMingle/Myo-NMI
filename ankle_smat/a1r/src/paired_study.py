"""Estimate local gains on the same starts and refit on independent ordinary and hard training panels."""
from host_gate import require_worker
require_worker()
from paired_direction import *
import search_cache
import joint_study as baseline
import grid_study as grid
from matched_progress import agreement,select

VARIANTS=dict(share=dict(exchange=2.,flexion=2.,progress=2.),
              knee=dict(exchange=2.,flexion=3.7,progress=2.),
              descent=dict(exchange=2.,flexion=2.,progress=5.),
              symmetric=dict(exchange=3.,flexion=2.,progress=2.))
def settings(path,v,j,seed):
    c=baseline.settings(path,v,0,seed)
    key=list(VARIANTS)[j%4]
    c.update(variant=key,paired=dict(VARIANTS[key]),prior_family=c['family'],prior_outer=c['outer'],
        method='constrained changes in paired full-foot force and knee errors, then independent matched training starts',
        family=sha('src/paired_study.py'),outer=sha('src/paired_run.py'),direction=sha('src/paired_direction.py'),
        match=sha('src/matched_progress.py'),cache=sha('src/search_cache.py'))
    return c

def validate(c,*,archived=False):
    def source(name):
        path='src/'+name+'.py'
        if not archived:return sha(path)
        from provenance import producer
        return producer(path,'paired')
    assert c['family']==source('paired_study') and c['outer']==source('paired_run')
    assert c['cache']==source('search_cache')
    assert c['direction']==source('paired_direction') and c['match']==source('matched_progress')
    assert c['variant'] in VARIANTS and c['paired']==VARIANTS[c['variant']] and c['focus']=='coupled'
    baseline.validate(dict(c,family=c['prior_family'],outer=c['prior_outer']),archived=archived)

def order(rows):
    def rank(j):
        r=agreement(rows[0],rows[j])
        gain=min(r.get('gains',[-1.,-1.]))
        return (not r['eligible'],not r['safe'],-float(gain),rows[j]['loss'])
    return sorted(range(1,len(rows)),key=rank)[:4]

def nominations(rows):
    return select(rows)

def optimization(folder,path,c):
    require_worker()
    validate(c);check()
    return search_cache.staged(_execute,folder,path,c)

def _execute(folder,path,c):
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
        for idx in order(probe):
            options.extend([keep[idx],.76*keep[idx],.44*keep[idx]])
        values=screen_rows('validation',options,hold,1110);idx=nominations(values)
        model=apply(w,beta,options[idx])
        compressed(dest/'initial.npz',**{f'p{i}':p for i,p in enumerate(model)})
        proof=list(workers.map(serialize_sweep,[(i,1110,model,str(dest/'heldout'/f'{i:02}.npz')) for i in hold]))
        for r,u in zip(proof,values[idx]['all'],strict=True):
            assert all(r[k]==u[k] for k in ('speed','drift','clearance','nsub','i','fall','hash'))
            assert r['ok']==u['ok'] or r['ok'] and u.get('detail')=='no complete exchanges on one or both sides'
        beat(sum(r['nsub'] for r in proof),sum(r['steps'] for r in proof),c['epochs']+2)
    rec=dict(spec=c,code=c['family'],parent=c['parent'],proposal=sha(dest/'initial.npz'),fit=fit,admitted=len(ordinary),panels=groups,epochs=steps,
             starts=launch,build=build,training=[r for r,y in base],anchors=[d['i'] for d in anchors],
             nominated=order(probe),pairs=[agreement(values[0],row) for row in values],probe=screen,preliminary=probe,checked=hold,validation=values,selected=idx,physical_steps=ns,control_steps=ctrl,
             cpu_s=measure()[0]-cpu,wall=time.time()-start,ppo=False)
    put(out,rec);return rec
def install_paired():
    prior.optimization=optimization
    prior.install_deep()
