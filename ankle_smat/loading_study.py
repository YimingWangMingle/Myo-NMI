"""A1 diagnostic of stance and event timing after the original reward and reset studies."""
from coverage_study import *
import copy,focus
LIMITS=dict(focus_starts=dict(interval=2),swing_braking=dict(weight=1.5,lead_s=.06,scale_deg=10.),
            support_knee=dict(weight=2.0,scale_deg=10.,minimum_BW=.2),
            load_curve=dict(weight=2.5,scale_BW=.4),
            half_stride=dict(weight=.25,scale=.14),
            ankle_excitation=dict(weight=.85,lead_s=.08,margin=.28,scale=.1))
def track(state,force,t):
    sensed=force>=S['contact_N']
    state['count']=np.where(state['on']!=sensed,state['count']+1,0)
    switch=state['count']>=round(HZ*S['debounce_s'])
    state['count'][switch]=0
    state['on'][switch]=sensed[switch]
    hit=switch&sensed
    state['last'][hit]=t
    return hit
class Loading(Coverage):
    def reset(self,c,horizon):
        order=c.get('focus_order')
        index=focus.choose(order,self.resets,self.lane,LANES) if order else None
        if order and index is None and 'stratify' in c['repair']:
            index=c['order'][(self.resets//2*LANES+self.lane)%96]
        if index is None:
            super().reset(c,horizon)
        else:
            rng=self.rng
            rng.integers(96)
            self.rng=Pick(index)
            try:
                super().reset(dict(c,repair=[k for k in c['repair'] if k!='stratify']),horizon)
            finally:self.rng=rng
        e=self.e
        self.timing=dict(count=np.zeros(2,dtype=int),on=vertical(e.m,e.d,self.feet)>=S['contact_N'],
                         last=self.anchor.copy(),previous=None)
    def snapshot(self):
        r=super().snapshot()
        r['local']['timing']=copy.deepcopy(self.timing)
        return r
    def reward(self,integral):
        terms=super().reward(integral)
        e=self.e;d=e.d;t=e.tick
        F=vertical(e.m,d,self.feet)
        hit=track(self.timing,F,t)
        last=self.timing['previous']
        if hit.any():self.timing['previous']=(int(t),int(np.argmax(hit)))
        ids=np.rint(np.clip((t-self.timing['last'])/self.period,0.,1.)*100).astype(int)
        bw=F/e.mg
        for name,h in self.c['loading'].items():
            if name=='focus_starts':continue
            weight=h['weight']
            if name=='swing_braking':
                idx=[11,28];v=d.qvel[idx]
                predicted=-np.degrees(d.qpos[idx]+h['lead_s']*np.maximum(0.,v))
                gap=np.maximum(0.,self.curve[:,1,0]-predicted)/h['scale_deg']
                # Only unweighted, extending knees. The reference is fixed, never a future frame.
                use=(F<S['contact_N'])&(v>0.)
                terms[5]-=weight*np.sum(use*np.minimum(3.,gap*gap))/HZ
            elif name=='support_knee':
                knee=-np.degrees(d.qpos[[11,28]])
                gap=(knee-self.curve[[0,1],1,ids])/h['scale_deg']
                loaded=bw>=h['minimum_BW']
                terms[5]-=weight*np.sum(loaded*np.minimum(gap*gap,3.))/HZ
            elif name=='load_curve':
                gap=(bw-self.curve[[0,1],3,ids])/h['scale_BW']
                terms[6]-=weight*np.mean(np.minimum(gap*gap,4.))/HZ
            elif name=='half_stride' and hit.any():
                if last is not None:
                    frac=(t-last[0])/float(np.mean(self.period))
                    same=hit[last[1]] or hit.sum()>1
                    terms[6]-=weight*(float(same)+min(2.,((frac-.5)/h['scale'])**2))
            elif name=='ankle_excitation':
                # Penalize risk in the on-policy action, with no change to the action.
                risk=np.clip((d.qpos[[12,29]]+h['lead_s']*np.maximum(0.,d.qvel[[12,29]])-h['margin'])/h['scale'],0.,1.)
                ctrl=d.ctrl.reshape(2,13)
                penalty=np.square(1.-ctrl[:,10:12]).mean(1)+np.square(ctrl[:,12])
                terms[10]-=weight*float(risk@penalty)/HZ
            elif name not in LIMITS:raise ValueError('unregistered factor')
        return terms
def cfg(q):
    keys=q['repairs']
    if len(keys)!=len(set(keys)):raise ValueError('duplicate')
    c=configuration(dict(q,repairs=[k for k in keys if k not in LIMITS]))
    c.update(repair=keys,loading={k:LIMITS[k] for k in keys if k in LIMITS},loading_code=sha(__file__))
    if 'focus_starts' in keys:
        if q['mode']!='bare' or H!='A':raise ValueError('unassisted only')
        proof=focus.register(STAGE/'support/A/landing',HISTORY/'focus.json')
        c.update(focus_order=focus.draw_order(proof,c['seed']),focus_proof=proof)
    return c
def review(folder):
    g=read(folder/'gate.json')
    assert g['group']=='dev' and g['n']==24 and g['reference']==sha(ROOT/'reference/dev_reference.npz')
    rows=[];ref=target()
    for i in range(24):
        base=folder/'90'/f'{i:02}'
        r=read(base.with_suffix('.json'))
        assert r['policy']==g['weights'] and r['index']==i and r['trajectory']==sha(base.with_suffix('.npz'))
        rec=dict(index=i,strict=r['strict'],complete=r['nsub']==108000,hard=r['hard'],fall=r['fall'])
        if rec['complete']:
            with np.load(base.with_suffix('.npz')) as v:
                hit=v['hit'];q=v['qpos'];F=v['vgrf_N']/(9.81*r['mass_kg'])
                touch=v['obs'][:,60:64].reshape(-1,2,2).sum(1)
                rec['rmse_touch_BW']=np.sqrt(np.mean((touch[500:]-F[500:])**2,axis=0))
                knees=[];peaks=[];cad=[];swing=[]
                for j in [0,1]:
                    loc=np.flatnonzero(hit[500:,j])+500
                    loc=loc[loc+5<len(q)]
                    if len(loc)<2:break
                    knee=-np.degrees(q[loc[:,None]+np.arange(6),11+j*17])
                    knees.append(knee.mean())
                    swing.append(float(-np.degrees(q[loc-3,11+17*j]).mean()))
                    peaks.append(np.max(F[loc[:,None]+[-1,0],j],axis=1).mean())
                    cad.append(120.*HZ/np.diff(loc).mean())
                if len(cad)==2:rec.update(knees=knees,peaks=peaks,cad=cad,swing=swing)
        rows.append(rec)
    eligible=[r for r in rows if 'knees' in r]
    def med(k):return np.median([r[k] for r in eligible],axis=0) if eligible else None
    # Reference values use the exact first 100 ms of a mean human cycle converted to percent.
    aim=[float(np.interp(np.arange(6)*100*ref['scalars'][j,0]/(120*HZ),np.arange(101),ref['curves'][j,1]).mean()) for j in (0,1)]
    knee=med('knees');cad=med('cad')
    why=dict(focus_starts=bool(g['mode']=='bare' and g['startup_falls']>=3 and (HISTORY/'focus.json').exists()),
             swing_braking=bool(eligible and np.min(med('swing'))<0. and np.max(aim-knee)>ref['tol'][1]),
             support_knee=bool(eligible and np.max(aim-knee)>ref['tol'][1]),
             load_curve=bool(eligible and (np.max(med('rmse_touch_BW'))>ref['tol'][3] or g.get('over',[0]*7)[3])),
             half_stride=bool(g['alternating_errors'] or (eligible and np.max(abs(cad-ref['scalars'][:,0]))>ref['tol'][4])),
             ankle_excitation=bool(g['hard']>0 and not g['force_errors']))
    return dict(code=sha(__file__),checkpoint=g['weights'],gate=sha(folder/'gate.json'),count=len(eligible),
                knee_deg=knee,knee_60ms_before_deg=med('swing'),reference_knee_deg=aim,impact_BW=med('peaks'),cadence=cad,touch_BW=med('rmse_touch_BW'),
                reference_cadence=ref['scalars'][:,0],support=why,plan=LIMITS,rows=rows)
def propose(q,d):
    done=q.setdefault('loading_tested',{}).setdefault(q['mode'],[])
    best=q['best'][q['mode']]
    return next((k for k in LIMITS if d['support'][k] and k not in done+best['repairs']),None)
def record(q):
    best=q['best'][q['mode']]
    d=review(SH/best['id'])
    if d['support']['focus_starts']:
        d['focus']=focus.register(STAGE/'support/A/landing',HISTORY/'focus.json')
    f=propose(q,d)
    put(HISTORY/f"loading-{q['next_id']:03}.json",dict(d,next_factor=f,source=best['id']))
    if not f:
        q.update(loading_active=False,loading_done=True,needs_audit=True,remaining_hypotheses=False)
        put(QUEUE,q)
        status('root_cause_review',best=q['best'],added=q['added'])
        return False
    q['loading_tested'][q['mode']].append(f)
    q.update(loading_pending=f,repairs=best['repairs']+[f],source=best['id'],
             pending_change=True,stalls=0,needs_audit=False,remaining_hypotheses=True,loading_active=True)
    put(QUEUE,q)
    return True
def execute():
    verify_start()
    q=read(QUEUE)
    if q['complete'] or q.get('loading_done'):return
    if not q.get('loading_active') and (q.get('remaining_hypotheses') is not False or not q['needs_audit']):
        raise ValueError('previous queue still active')
    while not q['complete']:
        peers=wait_peers()
        if H=='B' and len(q['jobs'])>=peers['main_planned']:
            if peers['main_done']:q['complete']=True;put(QUEUE,q);status('A1_branch_finished',best=q['best'],added=q['added']);return
            time.sleep(30);continue
        mode=q['mode']
        if not q.get('loading_pending') and not record(q):return
        c=cfg(q)
        if any(r['init']==q['source'] and r['mode']==mode and r['changed']==c['repair'] for r in q['jobs']):
            raise ValueError('duplicate')
        name=f"{q['branch']}-{q['next_id']:03}-{mode}"
        status('training',task=name,added=q['added'],parent=q['source'],repair=q['repairs'],workers=capacity()['workers'])
        ht.ENV=Loading(mode)
        ck=train(c,file_for(q),STAGE/'checkpoints'/H/name)
        summarize_coverage(ck)
        wait_peers()
        status('development',task=name,added=q['added']+W['aligned_steps'])
        gate=batch(name,mode,ck.with_suffix('.npz'),.9)
        q['loading_pending']=None
        q=update(q,name,gate,c)
        status('recorded',task=name,added=q['added'],metrics=summary(gate))
        if q['mode']!=mode or q['complete']:
            q.update(loading_done=True,loading_active=False)
            put(QUEUE,q)
            if not q['complete']:run()
            else:status('A1_branch_finished',added=q['added'],best=q['best'])
            return
if __name__=='__main__':
    if sys.argv[1:]!=['--resume']:raise SystemExit('supply --resume')
    with lock(ROOT/'ops/locks/A1'):execute()
