"""Fill measured spare CPU with an independent receding-horizon recovery experiment.
Linux SCHED_IDLE cannot displace the PPO sampling workers. The experiment has a finite input list.
"""
from host_gate import require_worker
require_worker()
from landing import *
from selector import *
import resource
def background():
    os.sched_setscheduler(0,os.SCHED_IDLE,os.sched_param(0))
    assert os.sched_getscheduler(0)==os.SCHED_IDLE
def guard():
    check()
    if any(p.exists() for p in (Q/'handoff.json',OUT/'approved-bare.json',Q/'freeze-wear')):raise InterruptedError('handoff')
    if pressure()['free_MiB']<1600:raise InterruptedError('memory')
def shoot(job):
    i,path,tape,frames,end=job
    e=sim();restore(e,i);m,d=e.m,e.d;f=load()[1].actor;w=policy_at(path)
    assert e.bank is bank('train')
    margin=clear(d.qpos);height=2.;cost=0.;capture=0.;fall=0;flight=0;low=0
    feet=foot_ids(m)
    for t in range(end):
        u=f(w,obs(e))
        if t<frames:u=np.clip(u+tape[t],-1,1)
        checked_step(e,u)
        h=d.qpos[e.height];height=min(height,h)
        margin=min(margin,e.min_gap)
        if t%2==1 or t==end-1:
            mj.mj_subtreeVel(m,d)
            com=d.subtree_com[0];v=d.subtree_linvel[0];feetpos=np.stack([d.site(k+'_heel_btm').xpos for k in 'rl'])
            grf=vertical(m,d,feet);load_both=np.max(grf)>20
            flight=0 if load_both else flight+2;low=max(low,flight)
            # Recover momentum by demanding a feasible forward capture foot and lateral convergence.
            xcap=com[0]+(v[0]-.9)*.28; ycap=com[1]+v[1]*.28
            ahead=np.max(feetpos[:,0]);outside=max(0,xcap-ahead-.18)
            lateral=max(0,abs(ycap-e.y0)-.17)
            capture=20*outside**2+10*lateral**2
            cost+=1.2*(v[0]-.9)**2+.8*v[1]**2+.22*v[2]**2+65*max(0,.865-h)**2+capture+.06*max(0,flight-3)**2+.15*max(0,grf.sum()/e.mg-1.5)**2
        if e.fell or margin< -1e-8:break
    utility=cost/(1+e.tick//2)+capture+5*(d.qpos[e.height]-.9)**2+.08*np.mean(tape**2)
    utility+=float(margin< -1.e-8 or e.fell)*(100+300*(1-e.tick/end))+50*max(0.,.02-margin)
    return (float(utility),e.tick,float(margin),float(height),low,e.d.time)
def certify(job):
    i,path,tape,save=job
    e=sim();restore(e,i);d=e.d;m=e.m;policy=policy_at(path);actor=load()[1].actor
    x=[];y=[];raw=[];a=[];q=[];v=[];g=[];fr=[];feet=foot_ids(m);seq=[];contact=[];flight=0;mx=0
    for t in range(500):
        o=obs(e);u=actor(policy,o);action=np.clip(u+tape[t],-1,1) if t<len(tape) else u
        if save:
            x.append(o);y.append(action);raw.append(u);a.append(d.act.copy());q.append(d.qpos.copy());v.append(d.qvel.copy())
        f=vertical(m,d,feet);contact.append(f)
        flight=0 if np.max(f)>=20 else flight+1;mx=max(mx,flight)
        checked_step(e,action);g.append(e.min_gap);seq.append(d.qpos.copy())
        if e.fell or e.min_gap< -1e-8:break
    dx=(d.qpos[e.x]-e.x0)/d.time;dy=e.prev_y-e.y0
    ok=bool(e.tick==500 and not e.fell and min(g)>=-1.e-8 and .65<=dx<=1.2 and abs(dy)<=1. and mx<=5)
    r=dict(index=i,split='train',steps=e.tick,nsub=round(d.time/DT),valid=ok,fall=e.fell,min_gap=min(g),speed=dx,dy=dy,max_flight=mx,frames=len(tape),state=arr(e.bank['state'][i]),trace=arr(np.array(seq)))
    if save:
        p=Path(save);compressed(p,obs=x,action=y,baseline=raw,qpos=q,qvel=v,act=a,grf=contact,margin=g,tape=tape)
        r.update(archive=sha(p),parent=sha(path));put(p.with_suffix('.json'),r)
    return r
def mpc(root,i,path,seed,nworkers):
    guard();rdir=root/f'{i:02}';rdir.mkdir(exist_ok=True,parents=True)
    proof=rdir/'outcome.json'
    if proof.exists():return read(proof)
    rng=np.random.default_rng([seed,i]);tape=np.empty((0,26));stages=[];steps=0;sub=0
    with concurrent.futures.ProcessPoolExecutor(nworkers,mp_context=multiprocessing.get_context('fork'),initializer=background) as pool:
        for depth in range(12):
            guard();ticks=len(tape);length=30 if depth<4 else 40
            mean=np.zeros((4,26));std=np.full_like(mean,.44 if depth<2 else .32)
            best=None;loss=float('inf');passes=[]
            for it in range(5):
                guard()
                z=rng.standard_normal((40,4,26))*std+mean;z[0]=mean
                if best is not None:z[1]=best
                seqs=[np.vstack((tape,residual(y,length))) for y in z]
                stop=ticks+length+10
                evaluations=list(pool.map(shoot,[(i,path,a,len(a),stop) for a in seqs]))
                steps+=sum(t[1] for t in evaluations);sub+=sum(round(t[-1]/DT) for t in evaluations)
                ranks=np.argsort([t[0] for t in evaluations])
                elite=z[ranks[:6]];mean=.15*mean+.85*elite.mean(0);std=np.maximum(.06,.20*std+.80*elite.std(0))
                if evaluations[ranks[0]][0]<loss:best=elite[0];loss=evaluations[ranks[0]][0]
                passes.append(dict(best=evaluations[ranks[0]],clean=sum(v[0]<100 for v in evaluations)))
                compressed(rdir/f'branch-{depth}-{it}.npz',params=z,metrics=evaluations)
                put(LOG/'mpc-progress.json',dict(index=i,at=time.time(),depth=depth,it=it,loss=loss,control_steps=steps,physical_steps=sub))
            options=[np.vstack((tape,residual(z,length))) for z in [best,mean,*elite]]
            out=list(pool.map(certify,[(i,path,y,None) for y in options]))
            steps+=sum(v['steps'] for v in out);sub+=sum(v['nsub'] for v in out)
            valid=[k for k,r in enumerate(out) if r['valid']]
            pick=valid[0] if valid else int(np.argmax([k['steps'] for k in out]))
            stages.append(dict(passes=passes,checks=out,ticks=ticks))
            if valid or depth==11 or max(q['steps'] for q in out)<=ticks+10:
                rep=pool.submit(certify,(i,path,options[pick],rdir/'example.npz')).result()
                assert rep['trace']==out[pick]['trace'] and rep['valid']==out[pick]['valid']
                steps+=rep['steps'];sub+=rep['nsub'];break
            tape=np.vstack((tape,residual(best,length)[:10]))
    r=dict(index=i,seed=seed,stages=stages,accepted=bool(valid),proof=rep,physical_steps=sub,control_steps=steps,parent=sha(path))
    put(proof,r);return r
def idle():
    guard();q=read('queue/idle.json');assert q['issuer']=='A' and q['inputs']==valid() and H in q['jobs']
    rows=[json.loads(r) for r in (LOG/'cpu.jsonl').read_text().splitlines() if json.loads(r)['seconds']>=59]
    if len(rows)<2 or max(t['project_cpu'] for t in rows[-2:])>=.95:return
    n=capacity()['workers'];spare=max(1,int(math.ceil((1-np.mean([z['project_cpu'] for z in rows[-2:]]))*n)))
    workers=min(n,spare+1)
    assert hasattr(os,'SCHED_IDLE') and pressure()['free_MiB']>2300
    root=OUT/'mpc'
    base=read(OUT/'leaders.json')['balanced'];p=OUT/'candidates'/base/'latest.npz'
    if not (root/'plan.json').exists():put(root/'plan.json',dict(host=H,inputs=q,model=str(p.relative_to(ROOT)),digest=sha(p),workers=workers,method='SCHED_IDLE',spare=spare))
    plan=read(root/'plan.json');p=Path(plan['model']);assert sha(p)==plan['digest']
    todo=q['jobs'][H]
    take=[];clock=time.monotonic();cpu=measure()[0]
    for i in todo:
        guard();assert i in q['legal']
        item=mpc(root,i,p,q['seed'],workers);take.append(item['accepted'])
        now=time.monotonic();spent=measure()[0]
        write_log(LOG/'idle.jsonl',dict(t=time.time(),index=i,physical=item['physical_steps'],success=item['accepted'],cpu_seconds=spent-cpu,wall=now-clock,scheduler='SCHED_IDLE'))
        clock=now;cpu=spent
    put(root/'summary.json',dict(proof=take,plan=plan))
def authorize():
    assert H=='A'
    a=read(OUT/'R1_audit/summary.json')
    # Only measured training failures from the frozen 96-start audit, with a matched comparison on the slower host.
    focus=read(OUT/'R1_transfer/summary.json')['unsolved'];assert all(i in a['hard'] for i in focus)
    remaining=[i for i in a['hard'] if i not in focus]
    jobs={'A':focus+remaining[::2],'B':[a['matched'][str(i)] for i in focus]+remaining[1::2]}
    put(Q/'idle.json',dict(issuer='A',scope='train only',jobs=jobs,seed=163632,legal=read(Q/'first.json')['legal'],inputs=valid()))
if __name__=='__main__':
    if sys.argv[1:]==['authorize']:authorize()
    elif len(sys.argv)==1:
        with lock(WORK/'idle.lock'):idle()
    else:raise SystemExit(2)
