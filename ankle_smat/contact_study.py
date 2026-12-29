"""One-factor A1 trials derived from muscle and foot-motion diagnostics at contact."""
from balance_study import *
CONTACT={'heel_descent':dict(height_m=.07,scale_m_s=.65,weight=4.),
         'extensor_lock':dict(near_deg=8.,weight=3.),
         'terminal_velocity':dict(near_deg=14.,scale_deg_s=110.,weight=3.)}
def landing_samples(v):
    # Confirmation is one 20 ms frame after a supra-threshold onset.
    offset,leg=np.nonzero(v['hit'][505:-6])
    t=offset+505
    heel=v['points'][:,[4,9],2];knee=-np.degrees(v['qpos'][:,[11,28]])
    velocity=-np.degrees(v['qvel'][:,[11,28]])
    ctrl=.5+.5*np.clip(v['action'][:,[8,21]],-1.,1.)
    a=v['act'][:,[8,21]]
    speed=(heel[t-1,leg]-heel[t-2,leg])*HZ
    data=np.c_[heel[t-3,leg],speed,knee[t-3,leg],velocity[t-3,leg],a[t-3,leg],ctrl[t-3,leg],ctrl[t-3,leg]>.99]
    if not all(np.any(leg==j) for j in (0,1)):raise ValueError('missing events')
    return np.array([data[leg==j].mean(0) for j in (0,1)])
def evidence47(folder):
    gate=read(folder/'gate.json')
    assert gate['job']=='sequential-047-bare' and gate['group']=='dev' and gate['n']==24
    assert gate['protocol']==sha(HERE/'protocol.yaml') and gate['mode']=='bare'
    assert gate['reference']==sha(ROOT/'reference/dev_reference.npz')
    metrics=[];ids=[]
    for i in range(24):
        p=folder/'90'/f'{i:02}.json';r=read(p)
        assert r['index']==i and r['policy']==gate['weights']
        if not r['strict']:continue
        assert sha(p.with_suffix('.npz'))==r['trajectory']
        with np.load(p.with_suffix('.npz')) as v:metrics.append(landing_samples(v))
        ids.append(i)
    assert len(ids)==gate['strict'] and len(ids)>0
    x=np.mean(metrics,axis=0)
    valid={'heel_descent':bool(gate['median'][3]>target()['tol'][3] and min(x[:,1])<-.65),
           'extensor_lock':bool(min(x[:,2])<0. and max(x[:,4])>.9),
           'terminal_velocity':bool(np.any((x[:,2]<0.)&(x[:,3]<-110.)))}
    return dict(gate=sha(folder/'gate.json'),ids=ids,RL=x,valid=valid,
       keys=['heel_z_m','heel_vz_m_s','flexion_deg','flexion_velocity_deg_s','rectfem_act','rectfem_exc','rectfem_exc_over_99_fraction'],
       time='-60 ms before confirmation except heel speed (-40 to -20 ms)',code=sha(__file__),terms=CONTACT)
def penalty_at(key,height,last,knee,vel,ctrl):
    spec=CONTACT[key]
    if key=='heel_descent':
        rate=np.minimum(0.,height-last)*HZ
        gap=(height<spec['height_m'])*np.square(rate/spec['scale_m_s'])
    elif key=='extensor_lock':
        # No actor overrides. Selective one-sided cost near full extension.
        window=np.clip(1.-knee/spec['near_deg'],0.,1.)*(vel<=0.)
        gap=window*ctrl**2
    elif key=='terminal_velocity':
        window=np.clip(1.-knee/spec['near_deg'],0.,1.)
        gap=window*np.square(np.minimum(vel,0.)/spec['scale_deg_s'])
    else:raise ValueError(key)
    return spec['weight']*float(np.sum(np.minimum(gap,3.)))/HZ
class Contact(Balance):
    def __init__(self,mode):
        super().__init__(mode)
        self.heel_sites=[self.e.m.site(s+'_heel_btm').id for s in 'rl']
        assert [self.e.m.actuator(i).name for i in (8,21)]==['rectfem_r','rectfem_l']
    def reset(self,c,horizon):
        super().reset(c,horizon)
        self.previous_z=self.e.d.site_xpos[self.heel_sites,2].copy()
    def snapshot(self):
        s=super().snapshot()
        s['local']['previous_z']=self.previous_z.copy()
        return s
    def reward(self,integral):
        terms=super().reward(integral)
        d=self.e.d;z=d.site_xpos[self.heel_sites,2]
        knee=-np.degrees(d.qpos[[11,28]]);vel=-np.degrees(d.qvel[[11,28]])
        for key in self.c['contact_terms']:
            terms[5]-=penalty_at(key,z,self.previous_z,knee,vel,d.ctrl[[8,21]])
        self.previous_z=z
        return terms
def recipe(q,proof):
    keys=q['repairs']
    if len(keys)!=len(set(keys)):raise ValueError('duplicate factors')
    c=setup(dict(q,repairs=[k for k in keys if k not in CONTACT]),proof)
    c.update(repair=keys,contact_terms={k:CONTACT[k] for k in keys if k in CONTACT},contact_study=sha(__file__))
    return c
def next_plan(q,proof):
    b=q['best']['bare']
    n=q['next_id']-q['contact_first']
    if n>=12:return None
    if n>0:
        last=q['jobs'][-1]
        if not last.get('rollback') and q['stalls']<3 and fresh(q,last['id'],last['changed']):
            return ('continue',last['id'],last['changed'])
    for k in CONTACT:
        if k not in q['contact_tested']+b['repairs'] and proof['valid'][k] and fresh(q,b['id'],b['repairs']+[k]):
            return (k,b['id'],b['repairs']+[k])
    return None
def prepare(q,e):
    if q.get('contact_mark')==q['next_id']:return True
    p=next_plan(q,e)
    b=q['best']['bare']
    if not p or p[0]!='continue':
        examine(b['id'],'bare')
        put(HISTORY/f"contact-{q['next_id']:03}.json",dict(source=b['id'],audit=review(SH/b['id']),plan=p,evidence=e))
    if not p:
        q.update(contact_active=False,contact_done=True,needs_audit=True,remaining_hypotheses=False,
                 source=b['id'],repairs=b['repairs'],pending_change=False)
        put(QUEUE,q)
        status('root_cause_review',added=q['added'],best=q['best'])
        return False
    k,source,keys=p
    if k!='continue':
        q['contact_tested'].append(k)
        q['stalls']=0
    # The repair is held for up to three consecutive misses. The original
    # dispatcher rolls back at the third miss and before changing a factor.
    q.update(contact_mark=q['next_id'],source=source,repairs=keys,pending_change=False,
             needs_audit=False,remaining_hypotheses=True)
    put(QUEUE,q)
    return True
def run_contact():
    verify_start();q=read(QUEUE)
    if H!='A':raise ValueError('sequential arm only')
    if q['complete'] or q.get('contact_done'):return
    if not q.get('contact_active'):
        if not (q.get('balance_done') and q['mode']=='bare' and not q['best']['bare']['passed'] and
                q['needs_audit'] and q.get('remaining_hypotheses') is False):raise ValueError('previous queue open')
        q.update(contact_active=True,contact_first=q['next_id'],contact_tested=[],tried=[],failed_changes=0)
    proof=read(HISTORY/'balance-proof.json')
    assert proof['code']==sha(HERE/'balance_study.py')
    e=evidence47(SH/'sequential-047-bare')
    while q['mode']=='bare' and not q['complete']:
        wait_peers()
        if not prepare(q,e):return
        if not fresh(q,q['source'],q['repairs']):raise ValueError('repeat')
        name=f"{q['branch']}-{q['next_id']:03}-bare"
        c=recipe(q,proof)
        status('training',task=name,added=q['added'],parent=q['source'],repair=q['repairs'],workers=capacity()['workers'])
        ht.ENV=Contact('bare')
        ck=train(c,file_for(q),STAGE/'checkpoints'/H/name)
        summarize_coverage(ck)
        wait_peers()
        status('development',task=name,added=q['added']+W['aligned_steps'])
        g=batch(name,'bare',ck.with_suffix('.npz'),.9)
        q=update(q,name,g,c)
        status('recorded',task=name,added=q['added'],metrics=summary(g))
    q.update(contact_active=False,contact_done=True)
    put(QUEUE,q)
    if not q['complete']:run()
    else:status('A1_branch_finished',added=q['added'],best=q['best'])
if __name__=='__main__':
    if sys.argv[1:]!=['--resume']:raise SystemExit('supply --resume')
    with lock(ROOT/'ops/locks/A1'):run_contact()
