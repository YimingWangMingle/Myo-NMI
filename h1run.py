"""H1 single-host controller. No network access, no dependency on a running coordinator."""
import os,sys,json,hashlib,subprocess as sp,shutil,time,signal,fcntl,traceback,csv,math
from pathlib import Path
import numpy as np
from c2common import S,R,SRC,H,N,sha,dump,get,iso,p0,path,fingerprint
from h1policy import measure,reasons,paired,qualifies,key,progress,revise,dominant
from h1roll import resources,initial,gate
CTR=R/'controls';CP=R/'checkpoints'
INTERVAL=65536
SAVE=16384
STOPPING=False

def append(p,v):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('a') as f:
        f.write(json.dumps(v,allow_nan=False,default=lambda x:x.item(),separators=(',',':'))+'\n')
        f.flush()
def csvwrite(f,rows):
    if not rows:return
    tmp=f.with_suffix('.writing')
    with tmp.open('w',newline='') as d:
        wr=csv.DictWriter(d,fieldnames=sorted(set().union(*(r.keys() for r in rows))))
        wr.writeheader();wr.writerows(rows)
    tmp.replace(f)
def sig(*args):
    global STOPPING
    STOPPING=True
def lock():
    fp=(R/'scheduler.lock').open('a')
    fcntl.flock(fp,fcntl.LOCK_EX|fcntl.LOCK_NB)
    return fp
def requested(controls=CTR):
    if STOPPING or (controls/'STOP').exists():return 'stopped'
    if (controls/'PAUSE').exists():return 'paused'
    if (controls/'VERIFY').exists():return 'verify'
    return None
def copy(src,dst):
    dst.parent.mkdir(parents=True,exist_ok=True)
    if dst.exists() and sha(src)==sha(dst):return
    tmp=dst.with_suffix(dst.suffix+'.copy')
    shutil.copyfile(src,tmp)
    assert sha(src)==sha(tmp)
    tmp.replace(dst)
def checkpoint(m):
    f=CP/('%012d.pt'%m.added)
    if not f.exists() or not f.with_suffix('.sha.json').exists():m.save(f)
    rec=get(f.with_suffix('.sha.json'));assert rec['digest']==sha(f)
    q=dict(path=str(f.relative_to(R)),sha=rec['digest'],added=m.added)
    dump(R/'current.json',q)
    return q
def current():
    rec=get(R/'current.json')
    if not rec:return None
    p=R/rec['path']
    if p.exists() and sha(p)==rec['sha']:return p
    for f in sorted(CP.glob('[0-9]*.pt'),reverse=True):
        v=get(f.with_suffix('.sha.json'))
        if v and sha(f)==v['digest'] and v['added']<=rec['added']:return f
    raise RuntimeError('no healthy checkpoint')
def base():
    return dict(host=H,added=0,sha=sha(S/'human.npz'),score=measure(get(R/'baseline/summary.json')),folder='baseline')
def verify(inbox):
    req=get(inbox/'request.json');h=inbox/'human.npz'
    assert req['host']!=H and sha(h)==req['sha'] and req['inputs']==sha(R/'inputs.json')
    label=req['sha']
    assert req['added']>0 and qualifies(req['score'])
    z=R/'recheck'/label
    rows=p0.batch('wide',range(24),['passive'],z,h,{},workers=N,save=True)
    report=dict(sha=label,host=H,at=iso(),inputs=sha(R/'inputs.json'),score=measure(rows))
    old=get(inbox/'summary.json')
    report['agreement']=all(x['start_sha']==y['start_sha'] and x['steps']==y['steps'] and x['passed']==y['passed']
        and all(abs(x[k]-y[k])<1.e-8 for k in ('gap','dy','speed','min_height','hinge'))
        for x,y in zip(rows,old)) and len(old)==24
    report['confirmed']=qualifies(report['score']) and report['agreement']
    dump(z/'verdict.json',report);dump(R/'verdict.json',report)
    return report
def diagnose(rows,history,updates):
    phase=[]
    for j in range(6):
        z=[v for v in rows if int(v['stride_fraction']*6)==j]
        phase.append(dict(phase=j,n=len(z),passed=sum(v['passed'] for v in z),late=sum(v['fall'] and v['seconds']>=20 for v in z),
            early=sum(v['fall'] and v['seconds']<20 for v in z),drift=sum(v['completed'] and v['abs_dy']>1 for v in z)))
    row=history[-1]
    v=dict(node=len(history),at=iso(),host=H,phase=phase,optimization=row['optimization'],
        signals=row.get('signals'),window=[dict(added=q['added'],passed=q['score']['passed'],late=q['score']['fall20_90'],
          survived60=q['score']['survived60'],drift=q['score']['med'],positive=q['score']['positive'],
          negative=q['score']['negative'],speed=q['score']['speed'],gap=q['score']['peak_gap']) for q in history[-8:]],
        rolling_term_mean=np.mean([u['terms'] for u in updates],axis=0).tolist(),change=row.get('decision'))
    dump(R/'reviews'/('%012d.json'%row['added']),v);dump(R/'review.json',v)
def metrics(updates):
    result={k:float(np.mean([v[k] for v in updates])) for k in ['kl','clip_fraction','value_loss','reward','action_saturation','actor_updates']}
    result['startup_steps']=sum(v.get('startup_steps',0) for v in updates)
    result.update(saturation=result.pop('action_saturation'),pi_batches=result.pop('actor_updates'),
        actor_total=updates[-1]['actor_total'],critic_total=updates[-1]['critic_total'],
        recovery_pool=updates[-1]['recovery_pool'],after60=sum(v['after60'] for v in updates))
    return result

class Session:
    def __init__(self):
        self.state=R/'status.json'
        self.initial=base()
        assert get(R/'ready.json')['inputs']==sha(R/'inputs.json')
        self.trials=sorted((R/'rounds').glob('*/node.json'))
        self.history=[get(p) for p in self.trials]
        self.best=self.history[-1]['best'] if self.history else self.initial
        self.recent=self.history[-1] if self.history else None
        self.completed=self.recent['added'] if self.recent else 0
        self.added=get(R/'current.json',{}).get('added',0)
        self.m=None
        self.burn=get(R/'discarded.json',{}).get('steps',0)
        self.start_at=get(R/'origin.json',dict(at=iso(),epoch=time.time()))
        self.parent=get(R/'current.json',{}).get('sha',sha(S/'human.pt'))
    def status(self,stage,**extra):
        prev=self.recent or self.initial
        z=dict(stage=stage,host=H,at=iso(),updated=time.time(),added=self.added,inherited=151552,assessed=self.completed,
            best=self.best,current=prev['score'],latest=prev['sha'],sps=prev.get('sps',0),
            since=self.start_at['at'],hardware=resources(),inputs=sha(R/'inputs.json'),
            decisions=len(self.history),discarded=self.burn,actual=self.added+self.burn,**extra)
        if self.history:
            best=max(self.history[-4:],key=lambda q:key(q['score']))
            z['window_best']={k:best[k] for k in ('host','added','sha','score')}
            z['last_change']=max((q['added'] for q in self.history if (q.get('decision') or {}).get('action')=='change'),default=0)
        dump(self.state,z)
    def stop(self,force=None):
        event=force or requested()
        if not event:return False
        if self.m is not None:
            checkpoint(self.m)
            self.m.close();self.m=None
        self.status(event)
        if event=='verify':
            verdict=verify(R/'inbox')
            self.status('confirmed' if verdict['confirmed'] else 'discrepancy')
        return True
    def records(self):
        # Rebuild the two small ledgers only at complete evaluation boundaries.
        rows=[];changes=[];nodes=[]
        for q in self.history:
            nodes.append({k:v for k,v in q.items() if k!='config'})
            if q['decision']:changes.append(q['decision'])
            for r in get(R/q['folder']/'summary.json'):
                rows.append(dict(**{k:r[k] for k in ('source','index','start_sha','seconds','completed','passed','fall','resets',
                  'speed','dy','abs_dy','peak_dy','gap','hinge','alt','motor','stride_fraction','min_height','steps','human',
                  'trace_sha','checked_torque_substeps')},host=H,added=q['added'],bad=bool(__import__('p0r_conf').hard(r)),
                  reason=','.join(reasons(r)) or 'pass'))
        csvwrite(R/'wide_episodes.csv',rows)
        for name,lst in [('progress',nodes),('changes',changes)]:
            dump(R/(name+'.jsonl'),''.join(json.dumps(r,default=lambda x:x.item(),allow_nan=False)+'\n' for r in lst),True)
        dump(R/'best_wide.json',self.best)
    def inspect(self):
        m=self.m;count=self.added;stage=R/'rounds'/f'{count:012d}';stage.mkdir(exist_ok=True)
        weight=stage/'human.npz';ck=checkpoint(m)
        if weight.exists():
            proof=stage/'reexport.npz'
            m.inference(proof)
            with np.load(proof) as x,np.load(weight) as y:
                for k in x.files:np.testing.assert_array_equal(x[k],y[k])
            digest=sha(weight)
        else:digest=m.inference(weight)
        self.status('evaluating',candidate=digest)
        rows=p0.batch('wide',range(24),['passive'],stage,weight,{},workers=m.n,save='h1')
        s=measure(rows)
        assert all(r['human']==digest for r in rows)
        pair=paired(get(R/'baseline/summary.json'),rows);csvwrite(stage/'paired.csv',pair)
        up=[get(R/'updates'/f'{k:012d}.json') for k in range(count-INTERVAL+4096,count+1,4096)]
        snapshot=dict(host=H,added=count,folder=str(stage.relative_to(R)),sha=digest,score=s)
        prev=self.best
        if key(s)>key(self.best['score']):self.best=snapshot
        if not s['bad']:dump(R/'last_safe.json',ck)
        else:dump(stage/'isolated.json',dict(gap=s['peak_gap'],hinge=s['hinge'],bad=s['bad']))
        peer=get(R/'peer.json')
        from h1diagnose import summary as audit
        signals=audit(stage)
        node=dict(**snapshot,signals={k:signals[k] for k in ('stride_vy','stride_time_s','outward','heading_error_max','right_abs_phase5','right_period_delta_s','vx_stride')},
            actual=count+self.burn,at=iso(),best=self.best,checkpoint=ck,parent=up[0]['parent'],sps=INTERVAL/sum(u['seconds'] for u in up),
            elapsed=time.time()-self.start_at['epoch'],config=m.c.copy(),config_hash=fingerprint(m.c),
            optimization=metrics(up),peer_added=peer.get('added') if peer else None,decision=None)
        self.history.append(node)
        if not qualifies(s):
            c,decision=revise(self.history,m.c,H,peer,[v.get('decision') for v in self.history])
            node['decision']=decision
            if decision:
                prior=next((v for v in reversed(self.history[:-1]) if v.get('decision')),None)
                if prior is not None:
                    decision['previous_window']=dict(parent=prior['sha'],start=prior['score']['passed'],
                        end=s['passed'],best=max(v['score']['passed'] for v in self.history[-4:]),
                        trend=decision['trend'],changed=prior['decision'].get('field'))
                decision['rollback']='numerical or repeated serious regression only'
                if len(self.history)>=12 and not decision['trend'] and not decision['improved']:
                    past=self.history[-5].get('decision') or {}
                    if not past.get('trend') and not past.get('improved'):diagnose(rows,self.history,up)
            m.c=c
        node['next']=m.c.copy()
        dump(stage/'node.json',node)
        self.recent=node;self.completed=count;self.records()
        if qualifies(s):
            dump(R/'candidate.json',dict(**snapshot,inputs=sha(R/'inputs.json'),checkpoint=ck))
            self.status('waiting');return True
        if self.best!=prev and self.best['score']['passed']>prev['score']['passed']:
            self.status('preview')
            sp.run([sys.executable,str(SRC/'h1media.py'),'preview',str(stage),f'H1-{H}-{count}'],check=True,stdin=sp.DEVNULL)
        self.status('trained')
        return False
    def recover(self,exc):
        # Quarantine a failed continuation. Never reuse its unfinished rollout.
        safe=get(R/'last_safe.json')
        k=safe['added'] if safe else 0
        if safe:assert sha(R/safe['path'])==safe['sha']
        z=R/'quarantine'/str(time.time_ns());z.mkdir(parents=True)
        log=dict(at=iso(),from_step=self.added,recovered_at=k,steps_discarded=self.added-k,
                 error=str(exc)[:190],reason='nonfinite update',lr=max(5.e-7,self.m.c['lr']*.5))
        dump(z/'cause.json',log)
        for parent in ('updates','checkpoints','rounds'):
            for f in sorted((R/parent).glob('[0-9]*')):
                step=f.name.split('.')[0]
                if step.isdigit() and int(step)>k:
                    (z/parent).mkdir(exist_ok=True)
                    f.rename(z/parent/f.name)
        if safe:dump(R/'current.json',safe)
        elif (R/'current.json').exists():(R/'current.json').rename(z/'current.json')
        self.burn+=self.added-k
        dump(R/'discarded.json',dict(steps=self.burn,latest=log))
        dump(R/'reduce_lr.json',log)
    def train(self):
        if self.stop():return
        if (R/'candidate.json').exists():self.status('waiting');return
        from h1ppo import PPO
        gate()
        dump(R/'origin.json',self.start_at)
        self.records()
        k=get(R/'throughput.json')['workers'];assert k<=resources()['cpu']
        p=current()
        self.status('restoring')
        self.m=m=PPO(initial(),k,p)
        self.added=m.added
        assert self.completed<=m.added<=self.completed+INTERVAL
        if self.recent:
            m.c=self.recent['next'].copy()
            if qualifies(self.recent['score']):
                dump(R/'candidate.json',dict(host=H,added=self.completed,sha=self.recent['sha'],folder=self.recent['folder'],
                    inputs=sha(R/'inputs.json'),score=self.recent['score'],checkpoint=self.recent['checkpoint']))
                self.status('waiting');return
        repair=get(R/'reduce_lr.json')
        if repair and repair['recovered_at']<=self.added<repair['recovered_at']+INTERVAL:
            m.c['lr']=repair['lr']
        if self.added>self.completed and self.added%INTERVAL==0 and self.inspect():return
        while not self.stop():
            gate()
            self.status('training',params=m.c,workers=m.n)
            try:
                u=m.update()
            except (FloatingPointError,RuntimeError) as exc:
                if not isinstance(exc,FloatingPointError) and not any(x in str(exc).lower() for x in ('nonfinite','non-finite','non finite')):raise
                self.recover(exc)
                raise
            self.added=m.added
            u.update(at=iso(),parent=m.hash,host=H)
            dump(R/'updates'/f'{self.added:012d}.json',u)
            if self.added%SAVE==0:checkpoint(m)
            if self.stop():break
            if self.added%INTERVAL==0 and self.inspect():break

def run():
    keep=lock()
    signal.signal(signal.SIGTERM,sig);signal.signal(signal.SIGINT,sig)
    task=Session()
    try:task.train()
    except BaseException as e:
        task.status('fault',error=type(e).__name__+' '+str(e)[:250])
        raise
    finally:
        if task.m is not None:task.m.close()
if __name__=='__main__':run()
