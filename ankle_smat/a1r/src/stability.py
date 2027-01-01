"""Allocate the eight synchronized PPO lanes to recovery practice and long-walk retention."""
from host_gate import require_worker
require_worker()
from bilateral_run import *
import bilateral_run as bilateral_api
from intervention import CycleLane
def branch_files():return {k:sha('src/'+k) for k in ('stability.py','handover_audit.py')}
def permit_stable():
    bilateral_api.permission()
    v=verify();x=read(Q/'stability.json')
    assert H==x['issuer']==x['worker']=='A' and x['scope']==x['stop_after']=='A1-R'
    assert x['mode']=='bare' and x['trainable']=='human' and x['expires']==v['expires'] and x['source']==branch_files()
    assert x['prior']==sha(Q/'bilateral.json') and x['lock']==valid()
    return x
def issue_stable():
    bilateral_api.permission();v=verify()
    t=Q/'stability.json'
    assert not t.exists()
    records=[]
    for n in (37,40):
        f=OUT/f'candidates/cycle-A-{n:05}'
        row=read(f/'full/result.json')
        assert row['score']['hard']==0 and row['score']['strict']<22 and row['sha']==sha(f/'latest.npz')
        h=read(f/'history.json');ends=[e for r in h for e in r['train_ends']]
        records.append(dict(parent=row['sha'],episodes=len(ends),visited=len(set(r[0] for r in ends)),hard_starts=sum(r[0] in v['hard'] for r in ends)))
    put(t,dict(issuer=H,worker='A',mode='bare',trainable='human',scope='A1-R',stop_after='A1-R',expires=v['expires'],prior=sha(Q/'bilateral.json'),
        lock=valid(),evidence=records,source=branch_files(),at=time.time()))
def pattern(j):
    sets=[[5,5,30,30,90,90,90,90],[5,5,5,30,30,30,90,90],[5,30,30,90,90,90,90,90],[5,5,5,5,30,30,90,90]]
    return dict(episode_s=sets[j%4],short_difficult=[.38,.56,.22,.42][(j//2)%4],unit='per-lane episode cap, seconds',
        rollout=4096,workers=8,horizon=512,epochs=8,bootstrap='value at non-fall truncation')
class Practice(CycleLane):
    def restore(self,state):
        # Process pools already pass copies. Retain this guarantee for direct repeated replay in one process.
        return super().restore(ppo.copy.deepcopy(state))
    def collect(self,job):
        lane,c,params,std,prev,n=job
        x=c['practice'];cap=x['episode_s'][lane]
        assert n==90 and cap in (5,30,90) and c['mode']=='bare' and c['natural'] and not c['recover']
        assert (x['horizon'],x['rollout'],x['epochs'])==(ppo.W['horizon'],ppo.W['rollout'],ppo.W['epochs'])
        return super().collect((lane,c,params,std,prev,cap))
    def reset(self,c,horizon):
        # Preserve the ordinary hard/normal mix for longer lanes and draw extra hard starts in short ones.
        options=c if horizon>5 else dict(c,recover=True,mix=c['practice']['short_difficult'])
        super().reset(options,horizon)
        assert self.i in c['legal'] and self.e.bank is bank('train') and self.e.suit is None
        assert self.e.tick==0 and self.limit==HZ*horizon
class PracticePPO(it.EnhancedPPO):
    def __init__(self,c,init,folder,workers):
        assert c['approval']==sha(Q/'stability.json') and c['mode']=='bare' and not c['recover']
        super().__init__(c,init,folder,workers)
    def train_batch(self):
        row=super().train_batch()
        # All 4096 actions are sampled anew in the original human environment.
        assert [a['local']['limit'] for a in self.lanes]==[t*HZ for t in self.c['practice']['episode_s']]
        hard=set(self.c['difficult'])
        row['practice']=dict(caps=self.c['practice']['episode_s'],completed_hard=sum(int(i in hard) for i,*_ in row['train_ends']),
            early_ends=sum(t<5*HZ and fall for _,t,fall,*_ in row['train_ends']),lane_end_indices=row['reset_indices'])
        if self.steps==self.c['steps']:
            ended=[e for r in self.logs for e in r['train_ends']]
            counts={i:sum(e[0]==i for e in ended) for i in self.c['legal']}
            put(self.path/'practice.json',dict(ended=len(ended),unique=sum(n>0 for n in counts.values()),counts=counts,
                reached_five=sum(e[1]>=250 for e in ended),hard_ends=sum(counts[i] for i in hard),
                hard_start_frames=sum(min(e[1],250) for e in ended if e[0] in hard),early_falls=sum(e[1]<250 and e[2] for e in ended),
                note='Finished training episodes only. Ongoing final episodes excluded from counts, not from PPO.'))
        return row
def practice_recipe(ticket,step,rows):
    permit_stable();v=verify();base,front,stall,info=s.analysis(rows,step)
    rollback=stall>=3 and stall%3==0
    j=sum(r['change'].startswith('start_practice') for r in rows)
    safe=[r for r in rows if r['score']['hard']==0 and r['score']['strict']>=18 and not r['score']['missing']]
    assert safe
    if not rollback:
        if j%4==2:base=min(safe,key=lambda r:r['score']['ratio'][3]+.2*r['score']['ratio'][1])
        elif j%4==1:base=min(safe,key=lambda r:(len(r['score']['early']),r['time']))
        else:base=min(safe,key=key)
    else:assert base['candidate']==front['balanced']
    p=OUT/'candidates'/base['candidate'];prior=read(p/'config.json')
    assert sha(p/'latest.npz')==base['sha']
    args={k:prior[k] for k in ['lr_h','kl_stop','mix','reward','onset_weight','aux','bc_steps','keep','bc_lr','rom','speed','fall','lateral_velocity']}
    caps=pattern(j)
    seed=1042056+step
    cfg=proposal('R1_recovery','bare','gait',seed,p/'latest.pt',v['legal'],v['hard'],'start_practice_'+str(caps['episode_s'].count(5)),
        'increase completed recovery examples per rollout with explicit training episode caps while retaining long steady walks',**args)
    cfg.update(practice=caps,intervention=prior.get('intervention',{}),approval=sha(Q/'stability.json'))
    return dict(config=cfg,teacher=None,parent=base['candidate'],leaders=front,metrics=classify(base),stall=stall,rollback=rollback)
def signature_practice():return {**bilateral_api.signed(),**branch_files()}
def setup_practice():
    it.install();s.recipe=practice_recipe
    ppo.Lane=Practice;block.PPO=PracticePPO;ppo.signature=signature_practice;block.signature=signature_practice
    pc.ForkingPickler.dumps(ppo.rollout)
def service_stable():
    permit_stable()
    with lock(WORK/'stability.lock'):
        marker=Q/'handoff.json'
        msg=dict(scope='A1-R',issuer='A',action='early recovery lane study',approved=False,ticket=sha(Q/'stability.json'))
        if (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():return
        if running('supervisor') and not marker.exists():
            with open(marker,'x') as f:f.write(jsonstr(msg))
            launch('handover_audit',[],'handover-audit')
        while any(running(t) for t in ['bilateral','forecast','stride','ppo','supervisor','observer']):
            check();time.sleep(4)
        if marker.exists():
            if read(marker)!=msg or (OUT/'approved-bare.json').exists():return
            os.replace(marker,LOG/f'maintenance-{int(time.time())}.json')
        if (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():return
        with lock(WORK/'stride.lock'):
            s.install=setup_practice
            if (Q/'observer.json').exists():launch('observer',[],'observer')
            s.start()
def resume_stable():
    if H!='A' or (Q/'after-bare.json').exists() or (OUT/'approved-bare.json').exists():return bilateral_api.resume_pair()
    if (ROOT/'STOPPED_AFTER_A1R').exists():raise SystemExit(3)
    if (ROOT/'STOP').exists():
        assert read(ROOT/'STOP')['scope']=='A1-R'
        os.replace(ROOT/'STOP',LOG/f'pause-{time.time_ns()}.json')
    permit_stable()
    if running('stability') or running('ppo') or running('supervisor'):return []
    return [launch('stability',[],'stability')]
if __name__=='__main__':
    if sys.argv[1:]==['issue']:issue_stable()
    elif not sys.argv[1:]:service_stable()
    elif sys.argv[1:]==['--resume','--stop-after','A1-R']:
        with lock(WORK/'resume.lock'):print(resume_stable())
    else:raise SystemExit(2)
