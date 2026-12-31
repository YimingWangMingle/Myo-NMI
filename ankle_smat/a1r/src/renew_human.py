"""Project verified training prefixes, preserve ordinary actions, then resample all PPO experience."""
from consistent_run import *
if H!='B':import stability as caps
import refresh_fit as fit_recovery
import load_credit
import intervention as train
if H!='B':
    class RenewLane(caps.Practice):
        def collect(self,job):
            lane,c,p,std,begin,n=job
            x=c['practice'];cap=x['episode_s'][lane]
            assert n==90 and cap in (5,30,90) and c['mode']=='bare' and c['natural']
            assert (x['horizon'],x['rollout'],x['epochs'])==(ppo.W['horizon'],ppo.W['rollout'],ppo.W['epochs'])
            assert c['variant'] in ('joint','gait') and c['legal']==read('queue/stride.json')['legal']
            return train.CycleLane.collect(self,(lane,c,p,std,begin,cap))
    class RenewPPO(caps.PracticePPO):
        def __init__(self,c,init,folder,workers):
            assert c['approval']==sha(Q/'stability.json') and c['mode']=='bare' and c['recover']==bool(c.get('teacher'))
            if c['recover']:
                t=OUT/c['teacher'];assert c['fresh']['summary']==sha(t/'summary.json')
                assert c['fresh']['origin']==sha(init.with_suffix('.npz'))==read(t/'summary.json')['meta']['parent']
            train.EnhancedPPO.__init__(self,c,init,folder,workers)
            if not self.steps and c['recover'] and c['fresh']['projection']:
                loc=folder/'fit'
                summary=fit_recovery.fit_and_verify(loc,init.with_suffix('.npz'),loc/'initial.npz',t,c['keep'])
                assert summary['proposal']==sha(loc/'initial.npz')
                head=weights(loc/'initial.npz')
                with self.T.no_grad():
                    for i,(p,x) in enumerate(zip(self.pi.parameters(),head,strict=True)):
                        if i<4:np.testing.assert_array_equal(x,p.numpy())
                        else:p.copy_(self.T.from_numpy(x.copy()))
                self.save('projected')
                for a,b in zip(ppo.pack(self.pi),head,strict=True):np.testing.assert_array_equal(a,b)
class CreditPPO(train.EnhancedPPO):
    def train_batch(self):
        a=super().train_batch()
        a['contact_credit']=[r['contact_credit'] for r in self.lanes]
        return a
def install_mode(role):
    train.install()
    if role=='A' and H!='B':
        ppo.Lane=RenewLane;block.PPO=RenewPPO
        block.training_data=fit_recovery.fresh_samples
    elif role=='B':
        ppo.Lane=load_credit.TransferLane;block.PPO=CreditPPO
    else:raise ValueError(role)
def library_for(p,rows,step,seed,v):
    # Reuse the archive only for the byte-identical policy it was made for.
    ident=sha(p/'latest.npz')
    for r in reversed(rows):
        root=OUT/'candidates'/r['candidate']/'rescue'
        if (root/'summary.json').exists():
            a=read(root/'summary.json')
            if a['meta']['parent']==ident and a['meta']['code']==sha('src/refresh_library.py'):
                assert a['meta']['hard']==v['hard'] and a['meta']['split']=='train'
                return root,a
    name=f'cycle-A-{step:05}';dest=OUT/'candidates'/name/'rescue'
    s.status('R1_R2',candidate=name,parent=p.name,mode='bare',change='renew_prefix_search',training_enabled=False,
           spent=sum(r['trained']['actual'] for r in rows),science_gate='NOT_PASSED',delivery_gate='PENDING')
    doc=fit_recovery.create_library(dest,p/'latest.npz',seed,name,OUT/'R1_rolling',read(OUT/'R1_audit/summary.json'),v)
    put(LOG/'stride.json',dict(name=name+'-prefixes',epoch=13,epochs=13,ticks=doc['control_steps'],physical=doc['physical_steps'],updated=time.time()))
    return dest,doc
def parent_for(rows,front,j,rollback):
    if rollback:return front['balanced']
    pool=[r for r in rows if r['score']['ratio'] and not r['score']['missing'] and r['score']['strict']>=17 and r['score']['hard']<=3 and r['candidate'].startswith('cycle-')]
    regular=[r for r in pool if r['score']['strict']>=22 and r['score']['hard']==0]
    if j%5==1 and regular:pool=regular
    elif j%5 in (0,2):return front['balanced']
    elif j%5==3:
        progress=[r for r in pool if r['change'].startswith('renew_')]
        if progress:pool=progress
    if not pool:return front['balanced']
    def quality(r):
        a=r['score'];v=a['ratio']
        return v[3]+1.5*v[1]+.15*v[4]+.11*(24-a['strict'])+.15*a['hard']
    return min(pool,key=quality)['candidate']
def selection(role,v,step,rows,front,stall,j):
    assert H==role and H in ('A','B')
    rollback=stall>=3 and stall%3==0
    src=parent_for(rows,front,j,rollback)
    p=OUT/'candidates'/src;prev=read(p/'config.json')
    parent=next(r for r in rows if r['candidate']==src)
    assert sha(p/'latest.npz')==parent['sha'] and parent['score']['mode']=='bare'
    args={k:prev[k] for k in ['lr_h','kl_stop','mix','reward','onset_weight','aux','bc_steps','keep','bc_lr','rom','speed','fall','lateral_velocity']}
    seed=2242056+2*step+int(H=='B')
    teacher=None
    if H=='A':
        root,doc=library_for(p,rows,step,seed,v)
        if doc['difficult'] and doc['hold']:
            teacher=str(root.relative_to(OUT))
            choice=j%6
            steps,keep,lr,project,aux=[(48,4.,3.e-5,True,2.),(128,3.,6.e-5,True,4.),(160,4.,8.e-5,False,3.),
                (64,8.,4.e-5,True,2.),(320,1.5,7.e-5,True,6.),(96,5.,6.e-5,False,5.)][choice]
            args.update(bc_steps=steps,keep=keep,bc_lr=lr,aux=aux,teacher=teacher)
            change='renew_'+('project_' if project else 'imitate_')+str(steps)
            purpose='match corrections to the current human and preserve unassisted ordinary and recovered trajectories'
        else:
            project=False
            args['onset_weight']=[1.28,1.73,1.07][j%3]
            change='renew_no_demos';purpose='no usable correction with retention controls, so use fresh early recovery practice only'
    else:
        plan=load_credit.plan(j)
        change='renew_credit_'+plan['name']
        purpose='distribute force transfer and knee error to the preceding muscle commands within each episode'
    c=proposal('R1_recovery' if H=='A' else 'R2_gait','bare','joint' if teacher else 'gait',seed,p/'latest.pt',v['legal'],v['hard'],change,purpose,**args)
    c.update(intervention=prev.get('intervention',{}),stride_ticket=sha(Q/'stride.json'),renew_ticket=sha(Q/'renew.json'))
    if H=='A':
        c.update(practice=prev.get('practice',caps.pattern(0)),approval=sha(Q/'stability.json'),fresh=dict(
            projection=project,origin=sha(p/'latest.npz'),summary=sha(root/'summary.json'),library=str(root.relative_to(OUT))))
    else:c.update(load_credit=plan)
    assert c['stance']==W['base_reward_weights']['stance'] and all(isinstance(c[k],(int,float)) for k in W['base_reward_weights'] if not k.startswith('exo') and k!='saturation')
    return dict(config=c,teacher=teacher,parent=src,leaders=front,metrics=classify(parent),stall=stall,rollback=rollback)
