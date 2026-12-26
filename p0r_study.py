"""Server A owns all Optuna state. B consumes immutable tickets via a file relay."""
from p0r_trial import *
from p0r_conf import key as rank
import statistics as stats,traceback
here=r/'outbox';there=r/'inbox'
end=control(r)['end']
def atomic_copy(src,dst):
    if dst.exists():
        if sha(src)!=sha(dst):raise ValueError('immutable checkpoint collision')
        return
    dst.parent.mkdir(parents=True,exist_ok=True)
    tmp=dst.with_suffix(dst.suffix+'.new')
    shutil.copyfile(src,tmp);os.replace(tmp,dst)
def publish(p,step):
    prefix=p.name+'-'+str(step)
    data={}
    for suffix in ('.npz','.pt'):
        ck=p/(f'{step:08d}'+suffix)
        atomic_copy(ck,here/(prefix+suffix))
        data[suffix]=sha(ck)
    return dict(prefix=prefix,hashes=data,step=step)
def reference(mode='human'):
    return dict(prefix='P0-'+mode,step=118784 if mode=='human' else 151552 if mode=='nominal' else 53248,
        hashes={ext:sha(models/(mode+ext)) for ext in ('.npz','.pt')})
def fetch(ref,ext):
    name=ref['prefix']
    if name.startswith('P0-'):choices=[models/(name[3:]+ext)]
    else:choices=[p/(name+ext) for p in (here,there)]
    for p in choices:
        if p.is_file() and sha(p)==ref['hashes'][ext]:return p
    return None
def ready(job):
    return all(fetch(ref,s) for ref in job['refs'].values() for s in ('.npz','.pt'))
def config(job):
    refs=job['refs']
    mode=job['params'].get('mode','human')
    return candidate(dict(job['params'],base_step=refs[mode]['step']),fetch(refs[mode],'.pt'),fetch(refs['human'],'.npz') if mode!='human' else None)
def model_dir(refs,path):
    for m in ('human','nominal','context'):
        for e in ('.npz','.pt'):atomic_copy(fetch(refs.get(m) or reference(m),e),path/(m+e))
def save_result(job,data):
    out=dict(at=iso(),ticket=job['tid'],agent=host,kind=job['kind'],**data)
    dump(r/'completed'/(job['tid']+'.json'),out)
    dump(here/('result-'+job['tid']+'.json'),out)
def steps(p):
    progress=get(p/'progress.json',{})
    c=get(p/'trial.json')
    return max(0,progress.get('step',c['base_step'])-c['base_step'])
def screens_path(tid,k):return f'score-{tid}-{k}.json'
def device_effect(rows,passive,bootstrap=False):
    assert len(rows)==len(passive)
    dif=[];gains=[];common=[]
    for a,b in zip(rows,passive):
        assert a['source']==b['source'] and a['start_sha']==b['start_sha']
        if not (a['completed'] and b['completed'] and a['per_m'] and b['per_m']):continue
        cost=100*(1.-a['per_m']/b['per_m'])
        common.append(cost)
        if a['passed'] and b['passed'] and abs(a['speed']-b['speed'])<=.03:
            gains.append(cost);dif.append(a['speed']-b['speed'])
    def avg(arr):return float(np.mean(arr)) if arr else None
    ci=None
    if bootstrap and gains:
        ci=np.quantile(np.random.default_rng(5601).choice(gains,(10000,len(gains))).mean(1),[.025,.975]).tolist()
    a,b=map(summarize,[rows,passive])
    stable=all(a[q]>=b[q] for q in ('completed','passed')) and (avg(dif) or 0)>=0
    return dict(n=len(gains),mean=avg(gains),ci=ci,delta_speed=avg(dif),stable=stable,
        common=len(common),exploratory=avg(common),demonstrated=bool(len(gains)>=10 and ci and ci[0]>0 and stable))
def control_result():
    p=materialize(fixed(host))
    rec=get(p/'result.json')
    if not rec:return False
    rec['ref']=publish(p,rec['step'])
    rec['added']=steps(p);rec['status']='complete'
    dump(here/('first-'+host+'.json'),rec)
    return True
def worker(job):
    kind=job['kind'];tid=job['tid']
    gate(45,True)
    if kind in ('wide_base','wide_final','probe','render') or kind.startswith(('blind-', 'device_base-')):
        from p0r_results import extra
        save_result(job,extra(job));return
    c=config(job);p=materialize(c)
    mode=c['mode'];envmode='passive' if mode=='human' else mode
    if (p/'receipt.json').exists():
        save_result(job,get(p/'receipt.json'));return
    started=time.time()
    log=r/'logs'/('trial-'+tid)
    parent=here if host=='A' else there
    dump(r/'active.json',dict(id=c['id'],ticket=tid,at=iso(),checkpoint=str(p),mode=mode))
    rc=0;cut=False;seen=0
    if steps(p)<c['budget'] and not (p/'PRUNE').exists():
        proc=launch(p)
        while proc.poll() is None:
            quicks=screens(p)
            if seen<len(quicks):
                for i,q in enumerate(quicks[seen:],start=seen+1):
                    dump(here/screens_path(tid,i),dict(step=q['step'],score=scalar(q['screen']),summary=q['screen'],id=p.name))
                seen=len(quicks)
            if (parent/('prune-'+tid+'.json')).exists() and not (p/'PRUNE').exists():
                dump(p/'PRUNE','approved median or stagnation cut',True)
            if not allow(0,True):break
            time.sleep(5)
        rc=proc.wait()
    if rc:
        dump(p/'fault.json',dict(at=iso(),returncode=rc,lines=(p/'training.log').read_text()[-1600:]))
        raise RuntimeError('training failed, see '+str(p/'fault.json'))
    quicks=screens(p)
    for i,q in enumerate(quicks,1):
        dump(here/screens_path(tid,i),dict(step=q['step'],score=scalar(q['screen']),summary=q['screen'],id=p.name))
    lead=best_quick(p);stem=p/f"{lead['step']:08d}.npz"
    cut=steps(p)<c['budget']
    if cut and not (p/'PRUNE').exists():raise ValueError('incomplete training')
    data=dict(status='pruned' if cut else 'complete',id=p.name,added=steps(p),config=c,checkpoint=str(stem),
        step=lead['step'],screen=lead['screen'],scores=[a['screen'] for a in quicks],at_step_time=iso(),
        elapsed_train=time.time()-started)
    if not cut:
        gate(120,True)
        human=stem if mode=='human' else fetch(job['refs']['human'],'.npz')
        dest=r/'eval'/('wide-'+p.name)
        rows=evaluate(dest,'wide',[envmode],human,{} if mode=='human' else {mode:stem},c['input_speed'])
        data.update(summary=summarize(rows))
        if mode!='human':
            b=evaluate(r/'eval'/('wide-passive-'+sha(human)[:14]),'wide',['passive'],human,{},c['input_speed'])
            data['effect']=device_effect(rows,b,True)
        # Publish only local leaders or mandated controls.
        prev=get(r/('local-'+mode+'.json'))
        data['ref']=dict(prefix=p.name+'-'+str(lead['step']),step=lead['step'],
            hashes={e:sha(stem.with_suffix(e)) for e in ('.npz','.pt')})
        if kind.startswith('horizon') or prev is None or selection(data)>selection(prev):
            data['ref']=publish(p,lead['step'])
            if prev is None or selection(data)>selection(prev):dump(r/('local-'+mode+'.json'),data)
    data['elapsed']=time.time()-started
    dump(p/'receipt.json',data);save_result(job,data)
def selection(item):
    s=item['summary'];e=item.get('effect')
    if e is not None:
        valid=not s['bad'] and s['passed']>=.90*s['n'] and e['n']>=10
        if valid:return (1,1,int(e['demonstrated']),e['mean'],*rank(s))
        return (1,0,0,0,*rank(s))
    return rank(s)
def state():
    statuses=[get(f) for f in (r/'completed').glob('*.json')]
    count=lambda k:sum(x.get('status')==k and x['kind'] not in ('probe','wide_base','device_base','blind','render') for x in statuses)
    dirs=[p.parent for p in (r/'trials').glob('*/trial.json')]
    progress=dict(host=host,at=iso(),complete=count('complete')+int((here/('first-'+host+'.json')).exists()),
        pruned=count('pruned'),failed=sum(x['status']=='failed' for x in statuses),added=sum(steps(p) for p in dirs),budget_yuan=0)
    dump(r/'stats.json',progress);dump(here/('stats-'+host+'.json'),progress)
    best=get(r/'leader.json',get(r/'local-human.json',{}))
    dump(r/'STATE.md','\n'.join([r.name+' '+host+' '+iso(),'截止 '+iso(end)+' 包月，本轮额外费用 0 元',
        '进度 '+json.dumps(progress,ensure_ascii=False),'另一机 '+json.dumps(get(there/('stats-'+('B' if host=='A' else 'A')+'.json'),{}),ensure_ascii=False)[:400],
        '最佳 '+str(best.get('id'))+' '+str(best.get('ref',{}).get('prefix')),
        '扩大集 '+json.dumps(best.get('summary'),ensure_ascii=False)[:440],
        '当前或最近任务 '+str(get(r/'active.json',{}).get('ticket')),
        '下一假设 '+str(get(r/'hypothesis.json',{}).get('kind','paired path and time horizon controls')),
        '只读检查 python src/p0r_auto.py status','已登记 Nominal 为唯一主主动组，最终盲评只开启一次。'])+'\n',True)
    return progress
def worker_main(job):
    try:worker(job)
    except Exception:
        detail=traceback.format_exc()[-2000:]
        print(detail,flush=True)
        save_result(job,dict(status='failed',added=0,error=detail))
        raise
def baseline_result():
    w=get(here/'base.json')
    if w is None:return None
    return dict(id='P0',ref=reference(),summary=w,config=DEFAULTS,checkpoint='P0/human.npz',added=0,status='complete')
class Owner:
    def __init__(self):
        import optuna as op
        op.logging.set_verbosity(op.logging.WARNING)
        self.op=op;self.studies={};self.trials={}
        self.storage='sqlite:///'+str(r/'study.sqlite')
        self.book=r/'book';self.book.mkdir(exist_ok=True)
        self.ledger=get(self.book/'ledger.json',[])
        self.results=get(self.book/'results.json',{})
        self.done=False
        self.finish=False
        self.deadline=end
    def save(self):
        dump(self.book/'ledger.json',self.ledger);dump(self.book/'results.json',self.results)
    def study(self,name):
        if name not in self.studies:
            op=self.op
            self.studies[name]=op.create_study(study_name=name,storage=self.storage,direction='maximize',load_if_exists=True,
                sampler=op.samplers.TPESampler(seed=5601+len(self.studies),n_startup_trials=4),
                pruner=op.pruners.MedianPruner(n_startup_trials=4,n_warmup_steps=2,n_min_trials=4))
        return self.studies[name]
    def trial(self,j):
        if j['tid'] not in self.trials:
            s=self.study(j['study']);t=s.trials[j['number']]
            self.trials[j['tid']]=self.op.trial.Trial(s,t._trial_id)
        return self.trials[j['tid']]
    def send(self,h,kind,refs,params,study=None,trial=None,extra=None):
        spec=dict(kind=kind,refs=refs,params=params,extra=extra or {})
        ident=fingerprint(spec)
        if any(o['key']==ident for o in self.ledger):return False
        if 'human' in refs and kind not in ('render','blind','device_base','probe','wide_base'):
            cc=config(spec)
            if cc['id'] in [j.get('cfg_id') for j in self.ledger] or cc['id'] in (fixed('A')['id'],fixed('B')['id']):return False
            spec['cfg_id']=cc['id']
        tid=f'{len(self.ledger):04d}-{h}-{ident[:10]}'
        job=dict(spec,tid=tid,host=h,at=iso(),epoch=time.time(),key=ident,code=version(),study=study,
                 number=trial.number if trial is not None else None)
        self.ledger.append(job);self.save()
        dump(here/('task-'+tid+'.json'),job)
        if trial is not None:
            self.trials[tid]=trial;trial.set_user_attr('ticket',tid);trial.set_user_attr('manifest',ident)
        print(iso(),'dispatch',tid,kind,params,flush=True)
        return True
    def collect(self):
        for job in self.ledger:
            tid=job['tid']
            if tid in self.results:continue
            folder=here if job['host']=='A' else there
            res=get(folder/('result-'+tid+'.json'))
            if job['study']:
                trial=self.trial(job)
                stage=self.study(job['study'])
                samples=[]
                for k in range(1,job['params']['budget']//16384+1):
                    q=get(folder/screens_path(tid,k))
                    if q is None:break
                    samples.append(q['score'])
                    if k not in trial._cached_frozen_trial.intermediate_values:
                        trial.report(q['score'],k)
                if not res and len(samples)>=2 and len(samples)<job['params']['budget']//16384:
                    count=sum(t.state==self.op.trial.TrialState.COMPLETE for t in stage.get_trials(deepcopy=False))
                    stale=len(samples)>=3 and max(samples[-2:])<=max(samples[:-2])
                    if count>=4 and (stale or trial.should_prune()):
                        dump(here/('prune-'+tid+'.json'),dict(at=iso(),reason='stalled' if stale else 'median'))
                if res:
                    state=res['status']
                    if state=='complete':
                        metric=scalar(res['screen'])
                        if res.get('effect') and res['effect']['n']>=10:
                            metric+=.05*np.tanh(res['effect']['mean'])
                        stage.tell(trial,float(metric),skip_if_finished=True)
                    else:stage.tell(trial,state=self.op.trial.TrialState.PRUNED if state=='pruned' else self.op.trial.TrialState.FAIL,skip_if_finished=True)
            if res:
                self.results[tid]=res
                print(iso(),tid,res['status'],res.get('summary',{}),flush=True)
                self.save()
        if not self.ledger:return
        dump(r/'ranking.json',[dict(id=x.get('id'),summary=x['summary'],ref=x.get('ref'),ticket=x.get('ticket'),config=x.get('config'))
            for x in sorted([v for v in self.results.values() if v.get('summary') and v.get('config',{}).get('mode')=='human'],key=selection,reverse=True)])
    def initial(self):
        q=[get(here/'first-A.json'),get(there/'first-B.json')]
        return [v for v in q if v and fetch(v['ref'],'.pt') and fetch(v['ref'],'.npz')]
    def best(self,mode='human'):
        options=([baseline_result(),*self.initial()] if mode=='human' else [])
        options+=[o for o in self.results.values() if o.get('status')=='complete' and o.get('config',{}).get('mode')==mode and o.get('ref')]
        options=[v for v in options if v and fetch(v['ref'],'.npz') and fetch(v['ref'],'.pt')]
        return max(options,key=selection) if options else None
    def busy(self,h):
        return [v for v in self.ledger if v['host']==h and v['tid'] not in self.results]
    def finished(self,k):
        return [v for v in self.results.values() if v['kind']==k and v['status']=='complete']
    def booked(self,k):return any(j['kind']==k and self.results.get(j['tid'],{}).get('status')!='failed' for j in self.ledger)
    def search(self,h,mode,lead,trial_base=None):
        hmode=mode=='human'
        ref=lead['ref'];cfg=lead['config'];s=lead['summary']
        all_done=[j for j in self.ledger if j['study'] and j['params']['mode']==mode]
        count=len(all_done)
        # Fair cohorts share the parent, budget, seed, evaluation set and architecture.
        cohort=count//10
        bank=self.book/(mode+'-epoch-'+str(cohort)+'.json')
        if not bank.exists():
            if hmode:
                fixed_params={k:cfg[k] for k in DEFAULTS}
                fixed_params.update(mode=mode,seed=5601+cohort,workers=8,budget=65536)
                options=self.initial()
                wider=max(options,key=selection)['config']['width'] if options else 66
                if cohort==0:fixed_params['width']=max(fixed_params['width'],wider)
                if cohort>0:fixed_params['width']=max(fixed_params['width'],66)
                if cohort>=3 and s['passed']<.9*s['n']:fixed_params['width']=67
                if cohort%3==0 and cohort>0:fixed_params['balanced']=bool(s['early'] or s['falls'])
                family='path' if cohort==0 else ('coverage' if s['early']>=2 or cohort%3==1 else ('bearing' if cohort%3==2 else 'path'))
                if family=='coverage':fixed_params['balanced']=True
                refs={'human':ref}
            else:
                fixed_params=dict(DEFAULTS,mode=mode,position=0.,lateral=0.,horizon=60,seed=5601+cohort,
                    width=cfg['width'],input_speed=cfg['input_speed'],load_cost=.10,lr=3e-5)
                family='load';refs={'human':ref,mode:trial_base or reference(mode)}
            dump(bank,dict(refs=refs,params=fixed_params,family=family))
        spec=get(bank);family=spec['family'];refs=spec['refs']
        name=f'{mode}-{cohort}-{family}'
        stage=self.study(name)
        for _ in range(10):
            tr=stage.ask();p=dict(spec['params'])
            if hmode:
                p['lr']=tr.suggest_float('lr',3e-6,3e-5,log=True)
                if family=='path':
                    p.update(position=tr.suggest_float('position',.1,5.,log=True),lateral=tr.suggest_float('lateral',5.,100.,log=True))
                elif family=='coverage':
                    p.update(bank_ratio=tr.suggest_categorical('bank_ratio',[.3,.7,1.]),horizon=tr.suggest_categorical('horizon',[30,60,90]))
                else:
                    p.update(heading=tr.suggest_float('heading',.25,15.,log=True),position=tr.suggest_float('position',.1,5.,log=True))
            else:
                p.update(lr=tr.suggest_float('lr',3e-6,8e-5,log=True),load_cost=tr.suggest_float('load_cost',.03,1.,log=True),
                         smooth=tr.suggest_float('smooth',.003,.1,log=True))
            if self.send(h,'tpe-'+family,refs,p,name,tr):
                dump(r/'hypothesis.json',dict(kind=name,leader=lead['id'],at=iso()))
                return True
            stage.tell(tr,state=self.op.trial.TrialState.PRUNED)
        return False
    def reserve(self,h):
        times=[v['elapsed'] for v in self.results.values() if v.get('agent')==h and v.get('elapsed') and v['status']=='complete']
        return (max(320 if h=='A' else 800,1.12*max(times[-4:])) if times else (480 if h=='A' else 1200))
    def remaining(self):return end-time.time()
    def plan(self):
        initial=self.initial()
        if not initial or not baseline_result():return
        leader=self.best()
        dump(r/'leader.json',leader)
        dump(here/'leader-A.json',leader)
        left=self.remaining()
        # Conservative render and transfer window. No blind activation without both gates.
        reserve=max(1800,900+2*self.reserve('A'))
        if (r/'decision.json').exists() and get(r/'decision.json').get('passed'):
            self.finish=True
        if left<=reserve or self.finish or (r/'FINALIZE').exists():
            self.closeout(leader);return
        if len(initial)<2 and not self.busy('A') and not self.booked('wide_base'):
            self.send('A','wide_base',{'human':reference()},{});return
        if len(initial)<2 and time.time()-get(r/'metadata.json',{}).get('epoch',os.stat(r/'metadata.json').st_mtime)<3300:return
        arm=max(initial,key=selection)
        for h in 'AB':
            if self.busy(h):continue
            if left<reserve+self.reserve(h):continue
            if not self.booked('horizon30') and h=='A':
                self.send(h,'horizon30',{'human':reference()},dict(DEFAULTS,width=arm['config']['width'],horizon=30,seed=5602));continue
            if not self.booked('horizon60') and h=='B':
                self.send(h,'horizon60',{'human':reference()},dict(DEFAULTS,width=arm['config']['width'],horizon=60,seed=5602));continue
            if not self.booked('horizon90') and h=='B':
                self.send(h,'horizon90',{'human':reference()},dict(DEFAULTS,width=arm['config']['width'],horizon=90,seed=5602));continue
            controls=all(self.finished('horizon'+str(n)) for n in (30,60,90))
            if not controls and time.time()-self.ledger[0]['epoch']<3600:
                if h=='A':
                    if not self.booked('wide_base'):
                        self.send(h,'wide_base',{'human':reference()},{});continue
                    # Identical extended 30 s control, new seed. Separate from the horizon comparison.
                    for seed in (5603,5604,5605,5606):
                        k='confirm30-'+str(seed)
                        if not self.booked(k):
                            self.send(h,k,{'human':reference()},dict(DEFAULTS,width=arm['config']['width'],horizon=30,seed=seed))
                            break
                continue
            if leader['summary']['passed']>=.90*leader['summary']['n'] and not leader['summary']['bad']:
                frozen=self.book/'frozen.json'
                if not frozen.exists():dump(frozen,leader)
                self.device(h,get(frozen));continue
            self.search(h,'human',leader)
    def policies(self,leader):
        refs={'human':leader['ref'],'nominal':reference('nominal'),'context':reference('context')}
        records={}
        for m in ('nominal','context'):
            ready0=self.finished('device_base-'+m)
            opts=ready0+[e for e in self.results.values() if e.get('config',{}).get('mode')==m and e['status']=='complete' and fetch(e['ref'],'.pt')]
            if opts:
                winner=max(opts,key=selection)
                refs[m]=winner['ref'];records[m]=winner
        return refs,records
    def device(self,h,leader):
        mode='nominal' if h=='A' else 'context'
        refs,records=self.policies(leader)
        if not self.booked('device_base-'+mode):
            self.send(h,'device_base-'+mode,refs,dict(mode=mode,input_speed=leader['config']['input_speed']));return
        if h=='B' and not self.booked('probe'):
            self.send(h,'probe',refs,dict(input_speed=leader['config']['input_speed']));return
        m=records.get('nominal')
        if m and m['effect']['demonstrated'] and ready(dict(refs=refs)) and len(records)==2 and self.finished('probe') and not m['summary']['bad'] and m['summary']['passed']>=.90*m['summary']['n']:
            path=self.book/'blind.json'
            if not path.exists() and self.remaining()>max(3600,2*self.reserve('B')+1800):
                dump(path,dict(refs=refs,lock=self.blind_lock(refs,leader)))
        if (self.book/'blind.json').exists():
            spec=get(self.book/'blind.json')
            if not self.booked('blind-'+h):
                self.send(h,'blind-'+h,spec['refs'],{},extra=spec['lock']);return
            if len(self.finished('blind-A')+self.finished('blind-B'))<2:return
            if not (r/'decision.json').exists():
                from p0r_results import decide
                raw=self.finished('blind-A')[0]['rows']+self.finished('blind-B')[0]['rows']
                d=decide(raw);dump(r/'decision.json',d);dump(here/'decision.json',d)
                if d['passed']:
                    dump(r/'verified-pass.json',d);self.finish=True;return
        self.search(h,mode,leader,refs[mode])
    def blind_lock(self,refs,leader):
        return dict(human=refs['human']['hashes']['.npz'],policies={m:refs['context' if m=='dynamic' else m]['hashes']['.npz']
            if m in ('dynamic','context','nominal') else None for m in p0.MODES},
            bank=sha(starts('blind')),speed=leader['config']['input_speed'],code=version(),primary='nominal',
            sources=get(starts('blind').with_suffix('.json'))['sources'],split={'A':list(range(15)),'B':list(range(15,30))},
            rules=dict(seconds=90,speed=[.81,.99],lateral=1,required=27,alternations=4,gap=50,torque=4,slew=32,
            pairs=10,match=.03,bootstrap=10000,seed=5601),at=iso())
    def closeout(self,leader):
        frozen=get(self.book/'frozen.json',leader)
        refs,records=self.policies(frozen)
        if (r/'verified-pass.json').exists():refs=get(self.book/'blind.json')['refs']
        if not self.booked('render') and not self.busy('A') and self.remaining()>1020:
            self.send('A','render',refs,dict(input_speed=frozen['config']['input_speed']),extra=dict(leader=frozen));return
        if not self.booked('wide_final') and not self.busy('B') and self.remaining()>1200:
            self.send('B','wide_final',refs,dict(input_speed=frozen['config']['input_speed']));return
        if self.finished('render') and (self.finished('wide_final') or self.remaining()<600) and not any(self.busy(h) for h in 'AB'):
            dump(here/'finish.json',dict(at=iso(),passed=(r/'verified-pass.json').exists()))
            self.done=True
def run_loop():
    if not control_result():raise RuntimeError('no control result')
    owner=Owner() if host=='A' else None
    parent=here if owner else there
    process=None;job=None
    last=0
    while allow():
        if time.time()-last>90:
            state();last=time.time()
            if host=='A' and (r/'study.sqlite').exists() and allow(20,True):
                import sqlite3
                with sqlite3.connect(r/'study.sqlite') as db,sqlite3.connect(r/'study-snapshot.dbcopy') as backup:db.backup(backup)
        if process and process.poll() is not None:
            if not (here/('result-'+job['tid']+'.json')).exists():
                save_result(job,dict(status='failed',added=0,error='worker process exited '+str(process.returncode)))
            process=None;state()
            if allow(45,True):
                sp.call([sys.executable,str(BASE/'p0r_results.py')])
        if owner:
            owner.collect()
            if allow(new=True):owner.plan()
            if owner.done:break
        else:
            for name in ('decision.json','leader-A.json'):
                if (there/name).exists():
                    dest=r/('leader.json' if name=='leader-A.json' else name)
                    record=get(there/name)
                    if record!=get(dest):dump(dest,record)
                    if name=='decision.json' and record.get('passed'):dump(r/'verified-pass.json',record)
            if (there/'finish.json').exists() and not process:break
        if not process and allow(20,True):
            for p in sorted(parent.glob('task-*-'+host+'-*.json')):
                j=get(p);tid=j['tid']
                if (here/('result-'+tid+'.json')).exists():continue
                if not ready(j):continue
                assert j['code']==version()
                receipt=r/'leased'/(tid+'.json')
                if receipt.exists():continue
                dump(receipt,dict(at=iso(),owner=host,key=j['key']))
                job=j
                with (r/'logs'/('run-'+tid)).open('a') as f:
                    process=sp.Popen([sys.executable,str(BASE/'p0r_study.py'),'execute',str(p)],stdout=f,stderr=sp.STDOUT)
                break
        if time.time()>=end-300 and not process:break
        time.sleep(12)
    state()
    if allow(45,True):
        from p0r_results import report
        report()
    if owner:owner.collect()
    if (r/'study.sqlite').exists():
        import sqlite3
        with sqlite3.connect(r/'study.sqlite') as db,sqlite3.connect(r/'study-snapshot.dbcopy') as copy:db.backup(copy)
    print('queue closed',iso(),flush=True)
if __name__=='__main__':
    if sys.argv[1:] and sys.argv[1]=='execute':worker_main(get(Path(sys.argv[2])))
    else:run_loop()

