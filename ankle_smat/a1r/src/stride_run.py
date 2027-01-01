"""A-only dispatch of the next set of human experiments, after a complete existing block."""
from host_gate import require_worker
require_worker()
import supervisor as s
from supervisor import *
import stride_search as opt
import intervention as it
from idle import certify
def additions():
    return {k:sha('src/'+k) for k in ['stride_run.py','stride_search.py','idle.py']}
def issue():
    assert H=='A';v=s.permit()
    hard=v['job']['hard']
    assert len(read(OUT/'R1_audit/summary.json')['invalid'])==7
    assert set(hard)==set(read(OUT/'R1_audit/summary.json')['hard'])
    normal=[x for x in v['job']['legal'] if x not in hard]
    assert len(normal)==77
    put(Q/'stride.json',dict(issuer='A',trainable='human',mode='bare',scope='A1-R',stop_after='A1-R',allowed=['A','B'],legal=v['job']['legal'],
      hard=hard,normal=normal,extra=additions(),parent=sha(Q/'service.json'),expires=v['until'],seed=342056,at=time.time()))
def verify():
    v=s.permit();q=read(Q/'stride.json')
    assert q['scope']==q['stop_after']=='A1-R' and q['mode']=='bare' and q['trainable']=='human' and q['issuer']=='A'
    assert q['parent']==sha(Q/'service.json') and q['extra']==additions() and q['expires']==v['until'] and H in q['allowed']
    assert v['job']['hard']==q['hard'] and v['job']['legal']==q['legal']
    assert set(q['normal']).isdisjoint(q['hard']) and sorted(q['hard']+q['normal'])==sorted(q['legal'])
    return q
def signature():return {**it.signature(),**additions()}
def audit_mpc():
    if H!='A':return
    src=OUT/'R1_search';dst=OUT/'R1_rolling';proof=dst/'summary.json'
    if proof.exists():return
    origin=read(src/'summary.json')
    missing=set(read(Q/'first.json')['hard'])-set(origin['difficult'])
    records=[];extra=[];clock=time.time();cpu0=measure()[0]
    dst.mkdir(exist_ok=True);(dst/'teachers').mkdir(exist_ok=True)
    for i in sorted(missing):
        root=OUT/'mpc'/f'{i:02}';record=read(root/'outcome.json')
        if not record['accepted']:continue
        p=read(OUT/'mpc/plan.json')['model'];assert sha(p)==record['parent']
        ex=root/'example.npz'
        assert record['proof']['archive']==sha(ex) and record['proof']['state']==arr(bank('train')['state'][i])
        with np.load(ex) as z:tape=z['tape']
        paired=certify((i,p,np.empty((0,26)),dst/f'control-{i:02}.npz'))
        rep=certify((i,p,tape,dst/f'check-{i:02}.npz'))
        assert rep['valid'] and rep['trace']==record['proof']['trace']
        # Never count an already successful parent as a new recovery caused by the residual.
        use=paired if paired['valid'] else rep
        path=dst/'teachers'/f'{i:02}.npz'
        srcfile=dst/(('control-' if paired['valid'] else 'check-')+f'{i:02}.npz')
        if not path.exists():os.link(srcfile,path)
        assert sha(path)==use['archive']
        put(path.with_suffix('.json'),dict(**{k:v for k,v in use.items() if k!='frames'},frames=len(tape),first=None,mode='bare',handoff_s=0. if paired['valid'] else len(tape)/50))
        records.append(dict(index=i,control=paired,residual=rep,source='retention' if paired['valid'] else 'rolling'))
        extra.append(i)
    if not extra:raise ArithmeticError('no new coverage from rolling audit')
    for i in origin['accepted']:
        for ext in ('.npz','.json'):
            p=src/'teachers'/f'{i:02}{ext}';t=dst/'teachers'/p.name
            if not t.exists():os.link(p,t)
            assert t.samefile(p)
    put(proof,dict(accepted=origin['accepted']+extra,difficult=origin['difficult']+extra,meta=origin['meta'],extra=records,
          checks_physical=sum(r[k]['nsub'] for r in records for k in ('residual','control')),cpu_s=measure()[0]-cpu0,wall=time.time()-clock,
          original=sha(src/'summary.json'),scope='train'))
def select(rows,j,stall,front):
    idx={r['candidate']:r for r in rows}
    if stall>=3 and stall%3==0:return idx[front['balanced']]
    eligible=[r for r in rows if r['score']['ratio'] and r['score']['hard']<=3 and r['score']['strict']>=17 and not r['score']['missing']]
    if j%5 in (0,1) or not eligible:return idx[front['balanced']]
    def loss(r):
        p=r['score'];z=np.array(p['ratio'])
        return 1.7*z[3]+.45*z[1]+.15*sum(np.maximum(z-1,0))+.022*(24-p['strict'])+.028*p['hard']
    return min(eligible,key=loss)
def recipe(ticket,step,rows):
    v=verify()
    j=sum('stride_ticket' in read(OUT/'candidates'/r['candidate']/'config.json') for r in rows)
    _,front,n,_=s.analysis(rows,step)
    parent=select(rows,j,n,front);fold=OUT/'candidates'/parent['candidate']
    if n>=3 and n%3==0:assert parent['candidate']==front['balanced']
    seed=v['seed']+2*step+int(H=='B')
    prior=read(fold/'config.json');args={k:prior[k] for k in ['lr_h','kl_stop','mix','reward','onset_weight','aux','bc_steps','keep','bc_lr','rom','speed','fall','lateral_velocity']}
    extra=prior.get('intervention',{})
    mark=j%5;teacher=None;spec=None
    group=j//5
    opt_count=sum(bool(read(OUT/'candidates'/r['candidate']/'config.json').get('stride')) for r in rows)
    if mark==1 and H=='A':
        teacher='R1_rolling';change='expanded_recovery_coverage'
        args.update(bc_steps=[48,96,128][group%3],keep=[3.,5.,1.5][group%3],bc_lr=4.e-5,aux=2.)
        why='use paired training-only rolling and zero-residual checks to cover previously missing difficult starts'
    elif mark==3:
        which=[0,2,3,4,5,6,7,8,9,1][group%10]
        weights0=prior['reward']['weights'].copy()
        weights0[which]=0. if weights0[which]>0 else [1.8,.8,1.6,.4,.4,.2,.25,.5,.4,.2][which]
        args['reward']=dict(prior['reward'],weights=weights0)
        change='ablate_'+NAMES[which];why='measure sensitivity to one constituent of the training reward, with identical official evaluation'
    else:
        variant=opt_count+int(H=='B')*2
        scale=[.28,.45,.18,.36,.58][(opt_count//4+int(H=='B'))%5]
        spec=opt.plan(seed,fold/'latest.npz',v['normal'],v['hard'],variant,scale)
        if opt_count>=4:
            spec['epochs']=12+2*((opt_count//4)%4)
            spec['replicas']=4;spec['horizon']=300 if group%2 else 250
        assert capacity()['workers']==8
        change=['stride_compliance','stride_knee','stride_rhythm','stride_ground_force'][variant%4]
        why='search phase-related output-layer directions by actual closed-loop training strides before resampling PPO'
    c=proposal('R1_recovery' if H=='A' else 'R2_gait','bare','joint' if teacher else 'gait',seed,fold/'latest.pt',v['legal'],v['hard'],change,why,**args)
    if teacher:c.update(teacher=teacher)
    c.update(intervention=extra,stride=spec,stride_ticket=sha(Q/'stride.json'))
    return dict(config=c,teacher=teacher,parent=parent['candidate'],leaders=front,stall=n,metrics=classify(parent),rollback=n>=3 and n%3==0)
class Student(it.EnhancedPPO):
    def __init__(self,c,init,folder,workers):
        started=time.time()
        assert c['stride_ticket']==sha(Q/'stride.json') and c['mode']=='bare'
        fresh=not (folder/'latest.pt').exists()
        if c.get('stride'):
            opt.optimize(folder,init.with_suffix('.npz'),c['stride'])
            s=read(folder/'search/summary.json')
            assert s['parent']==sha(init.with_suffix('.npz')) and s['spec']==c['stride']
        super().__init__(c,init,folder,workers)
        if c.get('stride') and fresh:
            candidate=weights(folder/'search/initial.npz')
            assert s['proposal']==sha(folder/'search/initial.npz')
            with self.T.no_grad():
                for j,(tensor,a) in enumerate(zip(self.pi.parameters(),candidate,strict=True)):
                    if j<4:np.testing.assert_array_equal(tensor.numpy(),a)
                    else:tensor.copy_(self.T.from_numpy(a.copy()))
            self.save('pre_ppo')
            for old,new in zip(candidate,weights(folder/'pre_ppo.npz'),strict=True):np.testing.assert_array_equal(old,new)
            put(folder/'initialization.json',dict(applied=bool(s['selected']),parent=c['parent'],init=sha(folder/'pre_ppo.npz'),receipt=sha(folder/'search/summary.json'),
                elapsed=time.time()-started,optimizer='unchanged inherited Adam moments',on_policy=False))
def enable():
    it.install();s.recipe=recipe
    block.PPO=Student;ppo.signature=signature;block.signature=signature
def transfer():
    # Retire only the previous bare scheduler at the documented between-block hold.
    # The marker conveys no approval. Real transition markers are never consumed here.
    q=verify();marker=Q/'handoff.json'
    with lock(WORK/'stride.lock'):
        while running('idle') and not (OUT/'mpc/summary.json').exists():
            check();time.sleep(6)
        if (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():return
        message=dict(scope='A1-R',action='bare worker maintenance',issuer='A',ticket=sha(Q/'stride.json'),approved=False)
        if running('supervisor') and not marker.exists():
            with open(marker,'x') as f:f.write(jsonstr(message))
        while running('supervisor') or running('ppo'):
            check();time.sleep(3)
        if marker.exists():
            if read(marker)!=message or (OUT/'approved-bare.json').exists():return
            os.replace(marker,LOG/f'maintenance-{int(time.time())}.json')
        if (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():return
        if H=='A':audit_mpc()
        s.install=enable;s.start()
if __name__=='__main__':
    if sys.argv[1:]==['issue']:issue()
    elif not sys.argv[1:]:transfer()
    else:raise SystemExit(2)
