"""Resumable 62-rollout human arm with immutable admission, BC and deterministic screens."""
from host_gate import require_worker
require_worker()
from runner import *
from judge import trajectory
from tasks import Q,task,math,concurrent,traceback
def training_data(folder,mode):
    s=read(folder/'summary.json')
    assert s['meta']['mode']==mode and s['meta']['split']=='train'
    hard=s['difficult']
    if not hard:raise ValueError('no valid recovery teacher')
    X=[];A=[];D=[];records=[]
    for i in s['accepted']:
        p=folder/'teachers'/f'{i:02}.npz';a=read(p.with_suffix('.json'));assert a['archive']==sha(p) and a['state']==arr(bank('train')['state'][i]) and a['valid'] and a['mode']==mode and a['first'] is None
        with np.load(p) as z:
            n=a['frames'] if i in hard else min(len(z['action']),150);X.extend(z['obs'][:n]);A.extend(z['action'][:n]);D.extend([i in hard]*n)
        records.append((i,n,i in hard))
    n_samples=sum(D);assert n_samples
    if mode=='bare':
        # Parent retention uses ordinary train-only frames. No development histories.
        audit=OUT/'R1_audit'
        if not audit.exists():audit=ROOT/'exchange/R1_audit'
        normal=read(audit/'summary.json')['normal']
        for i in normal:
            p=audit/f'{i:02}.npz'
            with np.load(p) as z:
                j=np.arange(0,len(z['action']),5)
                X.extend(z['obs'][j]);A.extend(z['action'][j]);D.extend([False]*len(j))
    return np.asarray(X,'f'),np.asarray(A,'f'),np.array(D),records
def teach(learner,teacher,root):
    c=learner.c;th=learner.T
    x,y,mask,records=training_data(teacher,c['mode'])
    a,b=np.flatnonzero(mask),np.flatnonzero(~mask)
    if not len(b):raise ValueError('no retention coverage')
    X=th.from_numpy(x);Y=th.from_numpy(y)
    weights=th.tensor(np.where(mask,.5/np.mean(mask),.5*c['keep']/np.mean(~mask)),dtype=th.float32)
    learner.teacher=X,Y,weights
    if learner.steps:return
    log=[]
    for g in learner.popt.param_groups:g['lr']=c['bc_lr']
    for i in range(c['bc_steps']):
        ids=learner.rng.choice(a,128);reg=learner.rng.choice(b,128)
        bc=(learner.pi(X[ids])-Y[ids]).square().mean();stay=(learner.pi(X[reg])-Y[reg]).square().mean()
        loss=bc+c['keep']*stay
        learner.popt.zero_grad(set_to_none=True);loss.backward()
        th.nn.utils.clip_grad_norm_(learner.pi.parameters(),.5,error_if_nonfinite=True);learner.popt.step()
        log.append(dict(update=i+1,BC=float(bc.detach()),retain=float(stay.detach())))
    for g in learner.popt.param_groups:g['lr']=c['lr_h']
    table(root/'bc.csv',log)
    put(root/'teacher.json',dict(accepted=records,frames=len(a),retain=len(b),updates=len(log),last=log[-1],source=sha(teacher/'summary.json')))
    learner.save('bc')
def execute(name,c,parent,teacher=None):
    check();allow(c['stage'],'human',c['mode'])
    assert c['parent']==sha(parent) and c['lock']==valid() and c['protocol']==sha('protocol.yaml') and c['steps']==253952
    assert read(OUT/'smoke/PASS.json')['resume_exact'] and c['input_speed']==.90
    folder=OUT/'candidates'/name;folder.mkdir(parents=True,exist_ok=True)
    config=folder/'config.json';head=folder/'latest.pt';history=folder/'history.json'
    if config.exists():assert read(config)==c
    else:put(config,c)
    if (folder/'trained.json').exists():
        assert read(folder/'trained.json')['snapshot']==sha(head);return folder
    start=time.time()
    m=Meter(name);learner=PPO(c,parent,folder,min(m.workers,LANES));start_steps=learner.steps
    try:
        if c['recover']:
            assert teacher is not None
            teach(learner,teacher,folder)
        while learner.steps<c['steps']:
            check()
            a=learner.train_batch();m.units+=BATCH
            assert a['actor_steps']>0 and np.isfinite([a['kl'],a['value_loss'],a['reward']]).all()
            score=float(np.mean([r['reward'] for r in learner.logs[-4:]]))
            if score>learner.best:
                learner.best=score;learner.save('best_train')
            if learner.steps%BATCH==0:
                learner.save('latest');put(history,learner.logs)
                put(folder/'progress.json',dict(at=time.time(),steps=learner.steps,rollouts=len(learner.logs),parent_chain=learner.base,stage=c['stage'],lineage=sha(parent),model=sha(folder/'latest.npz'),ppo=a))
            put(LOG/'training.json',dict(candidate=name,at=time.time(),host=H,mode=c['mode'],rollout=len(learner.logs),steps=learner.steps,steps_s=BATCH/a['seconds'],lease=time.time()+300))
            m.record('8 synchronized 512-step lanes, followed by one optimizer')
        saved=load_ck(learner.T,head)
        assert saved['added']==253952 and saved['lineage']==c['parent'] and len(saved['logs'])==62
        for x,y in zip(weights(head.with_suffix('.npz')),pack(learner.pi),strict=True):np.testing.assert_array_equal(x,y)
    finally:
        learner.close()
    m.record('optimizer block complete',True)
    put(folder/'trained.json',dict(time=time.time(),start=start,role=H,candidate=name,code=signature(),snapshot=sha(head),model=sha(head.with_suffix('.npz')),
        lineage=c['parent'],parent_steps=learner.base,additional=learner.steps,steps=learner.steps+learner.base,inherited=learner.base-P['source_steps'],resumed=start_steps,
        actual=sum(r['additional']>0 for r in learner.logs)*BATCH,reward_log=sha(history),teacher=False if teacher is None else sha(teacher/'summary.json')))
    return folder
def validate_candidate(name,c,folder,condition_id=None,prefix='full',screen=True):
    mode=c['mode'];cid=condition_id or dict(bare=2,mass=3,passive=5)[mode];model=folder/'latest.npz';wh=sha(model)
    assert read(folder/'trained.json')['model']==wh
    if screen:
        for sec in P['screen_seconds']:
            jobs=[]
            for split in ['train','dev']:
                tag=f'candidates/{name}/screen/{sec}/{split}'
                for i in P['screen_'+split]:jobs.append((tag,cid,i,model,sec,split))
            if not all((OUT/t[0]/f'{cid}-{t[2]:02}.json').exists() for t in jobs):
                pool(jobs,'screen-'+name+'-'+str(sec))
    tag=f'candidates/{name}/{prefix}';path=OUT/tag
    jobs=[(tag,cid,i,model,90,'dev') for i in range(24)]
    if not all((path/f'{cid}-{i:02}.json').exists() for i in range(24)):pool(jobs,prefix+'-'+name)
    score=evaluate(path,cid,model,False)
    if score['passed']:
        evaluate(path,cid,model,True)
    put(path/'result.json',dict(score=score,time=time.time(),cid=cid,candidate=name,host=H,sha=wh,config=sha(folder/'config.json'),prefix=prefix))
    return read(path/'result.json')
def run(name,c,parent,teacher=None):
    with lock(WORK/'ppo.lock'):
        start=time.time();folder=execute(name,c,parent,teacher)
        result=validate_candidate(name,c,folder)
        put(OUT/'registry'/(name+'.json'),dict(**result,trained=read(folder/'trained.json'),stage=c['stage'],variant=c['variant'],seed=c['seed'],change=c['change'],expected=c['expected'],parent=c['parent'],start=start))
        print(name,result['score']['strict'],result['score']['hard'],result['score']['hits'],flush=True)
        return result
def compare_arms():
    assert read(OUT/'smoke/PASS.json')['resume_exact']
    manifest=read(Q/'first.json')
    assert manifest['issuer']=='A' and manifest['scope']=='A1-R' and manifest['lock']==valid()
    parent=T/'latest.pt';n=manifest['seed']
    for arm in manifest[H]:
        check()
        teacher=None
        if arm in ('recovery','joint'):
            teacher=OUT/'R1_search';idx=0
            while not (teacher/'summary.json').exists():
                check()
                if (LOG/'recovery.log').exists() and 'Traceback' in (LOG/'recovery.log').read_text():raise RuntimeError('R1 search failure')
                time.sleep(8)
            from recovery import search
            while not read(teacher/'summary.json')['difficult']:
                idx+=1;teacher=OUT/('R1_search_expanded_'+str(idx))
                search(read(OUT/'R1_audit/summary.json'),teacher,idx)
        stage='R1_recovery' if arm in ('recovery','joint') else 'R2_gait'
        c=proposal(stage,'bare',arm,n,parent,manifest['legal'],manifest['hard'],arm,manifest['effects'][arm])
        if teacher:c['teacher']=teacher.name
        run('first-'+arm,c,parent,teacher)
    put(LOG/'first-done.json',dict(at=time.time(),role=H,arms=manifest[H]))
if __name__=='__main__':
    if sys.argv[1:]!=['first']:raise SystemExit(2)
    with lock(WORK/'first.lock'):compare_arms()
