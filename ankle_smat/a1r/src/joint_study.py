"""Training-only, simultaneous three-contact replay and unbranched walking. No pulse is supplied to the evaluated actor."""
from host_gate import require_worker
require_worker()
import joint_response as trial
from joint_response import *
import impact_study as last_study
import grid_study as grid

def settings(path,v,j,seed):
    k=j%4
    c=last_study.settings(path,v,0,seed)
    c.update(method='one human feedback policy on alternating three-contact states and two ordinary walks',
        family=sha('src/joint_study.py'),outer=sha('src/joint_run.py'),inner=sha('src/joint_response.py'),triple=sha('src/three_strikes.py'),
        ancestor=sha('src/impact_study.py'),previous=sha('src/impact_run.py'),reference=sha('logs/native/summary.json'),target=arr(templates()),
        starts=2,window=8,epochs=88,frames=306,step=.082,radius=.246,steer=[.12,1.2,.12,.12][k],
        micro=[.98,.98,.57,1.53][k],focus=['coupled','feedback','steady','landing'][k],branch_steps=112)
    return c
def validate(c,*,archived=False):
    def source(name):
        path='src/'+name+'.py'
        if not archived:return sha(path)
        from provenance import producer
        return producer(path,'joint')
    assert c['family']==source('joint_study') and c['outer']==source('joint_run') and c['inner']==source('joint_response') and c['triple']==source('three_strikes')
    before=dict(c,family=c['ancestor'],outer=c['previous'])
    if archived:last_study.validate(before,archived=True)
    else:last_study.validate(before)
    assert c['reference']==sha('logs/native/summary.json') and c['target']==arr(templates())
    assert c['starts']==2 and c['branch_steps']==112 and c['frames']==306 and c['epochs']==88 and c['window']==8
    assert c['step']==.082 and c['radius']==.246 and (c['steer'],c['micro'])==dict(coupled=(.12,.98),feedback=(1.2,.98),steady=(.12,.57),landing=(.12,1.53))[c['focus']]
    assert len(set(c['normal']+c['hard']))==89 and set(c['normal'][-20:]).isdisjoint(read('queue/stride.json')['normal'][:45])

def nominations(results):
    # Retain the unmodified actor in every short and long screen. No gain may be paid for with more hard violations.
    a=results[0]
    ids=[i for i,b in enumerate(results) if all(b[k]>=a[k] for k in ('safe','eligible','recovery')) and b['hard']<=a['hard']]
    def cost(i):
        y=results[i]
        if y['median'] is None:return 500.+y['loss']
        z=np.asarray(y['median'])/P['tol']
        return 3.4*z[3]+2.8*z[1]+.57*max(z)+.44*y['loss']+.51*z[4]+.25*z[5]
    return min(ids,key=cost)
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
        compressed(dest/'initial.npz',**{f'p{i}':p for i,p in enumerate(model)})
        proof=list(workers.map(serialize_sweep,[(i,1110,model,str(dest/'heldout'/f'{i:02}.npz')) for i in hold]))
        for r,u in zip(proof,values[idx]['all'],strict=True):
            assert all(r[k]==u[k] for k in ('speed','drift','clearance','nsub','i','fall','hash'))
            assert r['ok']==u['ok'] or r['ok'] and u.get('detail')=='no complete exchanges on one or both sides'
        beat(sum(r['nsub'] for r in proof),sum(r['steps'] for r in proof),c['epochs']+2)
    rec=dict(spec=c,code=c['family'],parent=c['parent'],proposal=sha(dest/'initial.npz'),fit=fit,admitted=len(ordinary),panels=groups,epochs=steps,
             starts=launch,build=build,training=[r for r,y in base],anchors=[d['i'] for d in anchors],
             probe=screen,preliminary=probe,checked=hold,validation=values,selected=idx,physical_steps=ns,control_steps=ctrl,
             cpu_s=measure()[0]-cpu,wall=time.time()-start,ppo=False)
    put(out,rec);return rec
def install_joint():
    prior.optimization=optimization
    prior.install_deep()
