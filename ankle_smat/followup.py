"""Post-audit A1 experiments. These change one training term and never alter the evaluator."""
import human_train as ht
from dispatch import *
HYPOTHESES=('anticipation','impact','recontact','period')
RULES=dict(anticipation=dict(lead_s=.060,margin_rad=.30,scale_rad=.10,weight=6.),
           impact=dict(max_bw=1.2,weight=4.),
           recontact=dict(short_fraction=.65,weight=.65),
           period=dict(weight=1.2))
class FollowupLane(Lane):
    def __init__(self,mode):
        super().__init__(mode)
        self.feet=foot_ids(self.e.m)
    def reward(self,integral):
        previous=self.anchor.copy()
        terms=super().reward(integral)
        e=self.e;d=e.d
        for key in self.c.get('special',[]):
            rule=RULES[key]
            if key=='anticipation':
                q=d.qpos[[12,29]];v=d.qvel[[12,29]]
                projected=q+rule['lead_s']*np.maximum(0.,v)
                excess=max(0.,float(np.max(projected))-rule['margin_rad'])
                terms[10]-=rule['weight']*min(2.,(excess/rule['scale_rad'])**2)/HZ
            elif key=='impact':
                grf=vertical(e.m,d,self.feet)/e.mg
                excess=np.maximum(0.,grf-rule['max_bw'])
                terms[6]-=rule['weight']*min(4.,float(excess@excess))/HZ
            elif key in ('recontact','period'):
                valid=(previous>=0)&(self.anchor==e.tick)
                if not np.any(valid):continue
                elapsed=(e.tick-previous[valid])/self.period[valid]
                if key=='recontact':
                    terms[6]-=rule['weight']*np.sum(elapsed<rule['short_fraction'])
                else:
                    terms[5]-=rule['weight']*np.sum(np.minimum(.5,(elapsed-1.)**2))
            else:raise ValueError('unexpected training factor')
        return terms

def audit(which,mode):
    rows=examine(which,mode)
    folder=SH/which/'90';traces=[]
    for i,row in enumerate(rows):
        with np.load(folder/f'{i:02}.npz') as v:
            hit=np.argwhere(v['hit'][501:])
            same=np.flatnonzero(np.diff(hit[:,1])==0)
            gaps=[(hit[j+1,0]-hit[j,0])/HZ for j in same]
            mass=read(folder/f'{i:02}.json')['mass_kg']
            bw=v['vgrf_N']/(mass*9.81)
            peak=bw.max(axis=0)
            q=v['qpos'][:,[12,29]];u=v['qvel'][:,[12,29]]
            bad=np.argwhere((q+.06*np.maximum(0.,u))>.30)
            traces.append(dict(i=i,first_over=row['first_over_s'],onset=row['early_fall'],
                 first_risk=float(bad[0,0]/HZ) if len(bad) else None,
                 short_recontact=sum(g<.7 for g in gaps),max_BW=peak,
                 sustained=bool(len(hit)>2),intervals=gaps))
    table(HISTORY/(which+'-mechanism.csv'),traces)
    gate=read(SH/which/'gate.json')
    metrics=dict(early_over=sum(t['first_over'] is not None and t['first_over']<.5 for t in traces),
                  high_impact=sum(max(t['max_BW'])>1.2 for t in traces),
                  extra_events=sum(t['short_recontact']>0 for t in traces),
                  cadence_over=gate.get('over',[0]*7)[4])
    return metrics

def training_config(q):
    arm=q['mode'];changes=q['repairs']
    regular=[v for v in changes if v in MODS]
    spec=[v for v in changes if v in RULES]
    assert len(regular)+len(spec)==len(set(changes))==len(changes)
    c=config(arm,q['seed'],regular)
    return dict(c,repair=changes,special=spec,terms={k:RULES[k] for k in spec},followup_code=sha(__file__))

def choose_new(q):
    mode=q['mode'];best=q['best'][mode]
    metrics=audit(best['id'],mode)
    done=q.setdefault('extra_tested',{}).setdefault(mode,[])
    why=dict(anticipation=metrics['early_over'],impact=metrics['high_impact'],
            recontact=metrics['extra_events'],period=metrics['cadence_over'])
    option=next((k for k in HYPOTHESES if why[k] and k not in done+best['repairs']),None)
    item=dict(audit=metrics,source=best['id'],new_factor=option,code=sha(__file__),plan=RULES,model=q['mode'])
    put(HISTORY/f"followup-{q['next_id']:03}.json",item)
    if option is None:
        q.update(needs_audit=True,remaining_hypotheses=False)
        put(QUEUE,q)
        status('root_cause_review',best=q['best'],added=q['added'],audit=metrics)
        return False
    done.append(option)
    q.update(needs_audit=False,source=best['id'],repairs=best['repairs']+[option],
             pending_change=True,stalls=0,followup=True)
    put(QUEUE,q)
    return True

def run():
    verify_start()
    q=read(QUEUE)
    if q['complete']:return
    if not (q.get('followup') or q.get('needs_audit')):raise ValueError('original queue still open')
    if q.get('remaining_hypotheses') is False:return
    if q['needs_audit'] and not choose_new(q):return
    while not q['complete']:
        peers=wait_peers()
        if H=='B' and len(q['jobs'])>=peers.get('main_planned',1):
            if peers.get('main_done',False):q['complete']=True;put(QUEUE,q);break
            status('waiting_matched_budget',added=q['added']);time.sleep(30);continue
        if q['needs_audit'] and not choose_new(q):return
        mode=q['mode']
        if not fresh_plan(q):
            if not choose_new(q):return
        put(QUEUE,q)
        job=f"{q['branch']}-{q['next_id']:03}-{mode}"
        dest=STAGE/'checkpoints'/H/job
        c=training_config(q)
        if any(t['init']==q['source'] and t['mode']==mode and t['changed']==q['repairs'] for t in q['jobs']):
            raise AssertionError('repeated configuration')
        status('training',task=job,added=q['added'],parent=q['source'],repair=q['repairs'],workers=capacity()['workers'])
        # fork inherits the lane instance. Action mapping, PPO objective and observations stay identical.
        ht.ENV=FollowupLane(mode)
        ck=train(c,file_for(q),dest)
        wait_peers();status('development',task=job,added=q['added']+W['aligned_steps'])
        gate=batch(job,mode,ck.with_suffix('.npz'),.9)
        q=update(q,job,gate,c)
        status('recorded',task=job,added=q['added'],metrics=summary(gate))
    status('A1_branch_finished',added=q['added'],best=q['best'])
if __name__=='__main__':
    if sys.argv[1:]!=['--resume']:raise SystemExit('supply --resume')
    with lock(ROOT/'ops/locks/A1'):run()
