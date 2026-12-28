"""Source-paired analysis. All failures retained in performance denominators."""
from h2audit import *
from h2plan import eligible

O=R/'report'
def mean(a):
    return float(np.mean(a)) if len(a) else None
def median(a):
    return float(np.median(a)) if len(a) else None
def boot(a):
    if len(a)<10:return None,None
    y=np.asarray(a,dtype=float)
    z=np.random.default_rng(5601).choice(y,size=(10000,len(y)),replace=True)
    return tuple(np.percentile(z.mean(1),[2.5,97.5]))

def summary(rows):
    z=[v for v in rows if v['completed']]
    p=[v for v in rows if v['passed']]
    def count(k):
        return sum(v[k] for v in rows)
    def avg(k):
        return mean([v[k] for v in z if v[k] is not None])
    r=rows[0]
    a=dict(split=r['split'],cap=r['cap'],ctl=r['ctl'],n=len(rows),passed=count('passed'),
           completed=len(z),falls=count('fall'),severe=count('severe'),gap50=count('gap50'),
           late_fail=len(z)-len(p),drift_over_1=sum(v['abs_dy']>1 for v in z),
           speed_fail=sum(not .81<=v['speed']<=.99 for v in z),alt_fail=sum(v['alt']<4 for v in z),
           inactive=sum(not v['active_ok'] for v in rows),
           hard_fail=sum(not v['hard'] for v in rows),hinge=sum(v['hinge']>0 for v in rows),
           speed=avg('speed'),med_end_abs_dy=median([v['abs_dy'] for v in z]),
           J=avg('J'),J4=avg('J4'),J22=avg('J22'),J_s=avg('J_s'),J4_s=avg('J4_s'),J22_s=avg('J22_s'),
           motor_rms_R_Nm=avg('rmsR'),motor_rms_L_Nm=avg('rmsL'),positive_J=avg('pos_work'),
           negative_J=avg('neg_work'),fallback=avg('fallback'),max_gap=max(v['gap'] for v in rows))
    for t in (5,20,50,60,90):
        a[f'at{t}']=sum(v['steps']>=1200*t for v in rows)
    edge=[0,5,20,50,60,90]
    for l,h in zip(edge,edge[1:]):
        a[f'fall_{l}_{h}']=sum(v['fall'] and 1200*l<=v['steps']<1200*h+int(h==90) for v in rows)
    assert sum(a[k] for k in a if k.startswith('fall_'))==a['falls']
    return a

def paired(x,y,tag,cap,k,info,exclusions,detail,mpairs,names,aux):
    left,right={v['source']:v for v in x},{v['source']:v for v in y}
    assert set(left)==set(right) and len(left)==len(x)==len(y)==24
    pairs=[(left[i],right[i]) for i in sorted(left)]
    base=dict(comparison=tag,cap=cap,window=k.strip('_') or 'w0_90',test=x[0]['ctl'],reference=y[0]['ctl'])
    valid=[]
    rejected={}
    for a,b in pairs:
        assert a['start_sha']==b['start_sha'] and a['history_sha']==b['history_sha'] and a['source']==b['source']
        reason=('both_not_strict' if not (a['passed'] or b['passed']) else 'test_not_strict' if not a['passed'] else
                'reference_not_strict' if not b['passed'] else
                'invalid_distance_or_cost' if a.get(k+'J') is None or b.get(k+'J') is None or b[k+'J']<=0 else
                'speed_mismatch' if abs(a[k+'speed']-b[k+'speed'])>.03 else None)
        record=dict(base,source=a['source'],test_id=a['id'],ref_id=b['id'],speed_test=a.get(k+'speed'),speed_ref=b.get(k+'speed'))
        assert (reason is None)==eligible(a,b,k)
        if reason:
            rejected[reason]=rejected.get(reason,0)+1
            exclusions.append(dict(record,reason=reason,fall_test=a['fall'],fall_ref=b['fall']))
        else:
            valid.append((a,b))
            detail.append(dict(record,J_test=a[k+'J'],J_ref=b[k+'J'],pct=100*(1-a[k+'J']/b[k+'J'])))
    n=len(valid)
    assert n+sum(rejected.values())==24
    passed=lambda rows:sum(v['passed'] for v in rows)
    falls=lambda rows:sum(v['fall'] for v in rows)
    row=dict(base,total=24,common_complete=sum(a['completed'] and b['completed'] for a,b in pairs),
             common_strict=sum(a['passed'] and b['passed'] for a,b in pairs),n=n,
             test_only=sum(a['passed'] and not b['passed'] for a,b in pairs),
             ref_only=sum(b['passed'] and not a['passed'] for a,b in pairs),passed_test=passed(x),passed_ref=passed(y),
             falls_test=falls(x),falls_ref=falls(y),speed_excluded=rejected.get('speed_mismatch',0),
             invalid=rejected.get('invalid_distance_or_cost',0),severe_test=sum(v['severe'] for v in x),
             severe_ref=sum(v['severe'] for v in y),
             speed_MAE_test=mean([abs(a[k+'speed']-.90) for a,b in valid]),
             speed_MAE_ref=mean([abs(b[k+'speed']-.90) for a,b in valid]),
             mean_abs_speed_diff=mean([abs(a[k+'speed']-b[k+'speed']) for a,b in valid]),
             identical=all(a['id']==b['id'] for a,b in pairs))
    for metric in ['J','J4','J22','J_s','J4_s','J22_s']:
        d=[a[k+metric]-b[k+metric] for a,b in valid]
        v=[100*(1-a[k+metric]/b[k+metric]) for a,b in valid if b[k+metric]>0]
        row[metric+'_test']=mean([a[k+metric] for a,b in valid])
        row[metric+'_ref']=mean([b[k+metric] for a,b in valid])
        row[metric+'_delta']=mean(d)
        row[metric+'_pct']=mean(v)
        if metric in ('J','J4','J22'):
            row[metric+'_lo'],row[metric+'_hi']=boot(v)
    if n:np.testing.assert_allclose(row['J_delta'],row['J4_delta']+row['J22_delta'],atol=1e-10)
    row['enough']=n>=10
    row['positive']=bool(n>=10 and row['J_lo']>0 and passed(x)>=passed(y) and falls(x)<=falls(y)
                          and row['speed_MAE_test']<=row['speed_MAE_ref'] and not (row['severe_test']+row['severe_ref']))
    row['primary']=bool(not k and (tag=='lookup-uniform' or (tag=='Phase-Passive' and cap=='Mild')))
    row['status']='insufficient' if n<10 else 'positive' if row['positive'] else 'no positive signal'
    if tag=='capacity-Normal' or (tag=='Phase-Passive' and cap=='Mild'):
        for i,name in enumerate(names[:26]):
            values=[(aux[a['id']]['per'][k][i],aux[b['id']]['per'][k][i]) for a,b in valid]
            delta=[a-b for a,b in values]
            lo,hi=boot(delta)
            mpairs.append(dict(base,muscle=name,target=i in GROUP,n=n,J_test=mean([a for a,b in values]),
                               J_ref=mean([b for a,b in values]),delta_J=mean(delta),lo=lo,hi=hi))
    info.append(row)
    return row

class Study:
    def __init__(self):
        O.mkdir(parents=True,exist_ok=True)
        self.rows,self.aux,self.audit=join()
        self.names=get(R/'identity.json')['names']
        self.choice=get(R/'choice.json')
        self.uni=self.choice['uniform']['chosen']
        self.look=self.audit['lookup']
        self.swap=self.audit['swap']
        self.group={}
        for r in self.rows:self.group.setdefault((r['split'],r['cap'],r['ctl']),[]).append(r)
        self.conditions=[summary(g) for g in self.group.values()]
        self.cond={(q['cap'],q['ctl']):q for q in self.conditions if q['split']=='wide'}
        self.pairs=[]
        self.ex=[]
        self.detail=[]
        self.muscle=[]
        self.results={}
        self.unavailable=[]
    def wide(self,c,a):
        return self.group['wide',c,a]
    def compare(self,c,a,b,tag=None,ref=None):
        tag=tag or (a+'-'+b)
        if a is None or b is None:
            self.unavailable.append(dict(comparison=tag,cap=c,test=a,reference=b))
            return
        for l,h in WINDOWS:
            k=win(l,h)
            if k and (l,h) not in WINDOWS[:3] and tag!='capacity-Normal':continue
            row=paired(self.wide(c,a),self.wide(ref or c,b),tag,c,k,self.pairs,self.ex,self.detail,
                       self.muscle,self.names,self.aux)
            self.results[tag,c,k]=row
    def analyze(self):
        for c in CAP[1:]:self.compare(c,P,P,'capacity-Normal',CAP[0])
        for c in CAP[:4]:
            for a in ALL:self.compare(c,a,P)
            self.compare(c,Y,F)
            for a in ACT[1:]:self.compare(c,a,Y)
            self.compare(c,self.look[c],self.uni,'lookup-uniform')
            self.compare(c,self.swap[c],self.uni,'swapped-uniform')
            self.compare(c,self.look[c],self.swap[c],'lookup-swapped')
        self.audit['unavailable']=self.unavailable
        self.audit['cue_steps_checked']=self.audit.pop('equivalent_control_steps')
        self.audit['available_lookup_states']=sum(q is not None for q in self.look.values())
        from h2safety import compare_passive
        self.screen=compare_passive()
        put(O/'screening_diagnosis.json',self.screen)
        table(O/'selection_scores.csv',[dict(scope=c,chosen=q['chosen'],**score) for c,q in
              [('uniform',self.choice['uniform'])]+list(self.choice['lookup'].items()) for score in q['scores']])
        table(O/'episodes.csv',self.rows)
        table(O/'conditions.csv',self.conditions)
        table(O/'paired.csv',self.pairs)
        table(O/'pair_exclusions.csv',self.ex)
        table(O/'valid_pairs.csv',self.detail)
        table(O/'muscles.csv',self.muscle)
        table(O/'failures.csv',[r for r in self.rows if not r['passed'] or r['gap50']])
        keys=('id','host','source','completed','passed','fall','seconds','min_height','hard','severe','hinge','motor',
              'rmsR','rmsL','minR','minL','maxR','maxL','slew','actual_slew','actual_error','active_ok','ramp','guard',
              'limited','fallback','gap','gap50','pos_work','neg_work','steps','resets')
        table(O/'safety.csv',[{**{k:r[k] for k in keys},**{k:v for k,v in self.aux[r['id']].items() if k!='per'}}
                              for r in self.rows])
        put(O/'audit.json',self.audit)
        self.choose_media()
    def pick(self,keys):
        groups=[{v['index']:v for v in self.wide(*key)} for key in keys]
        # One prespecified Passive reference per display, even when it is not a panel.
        ref={r['index']:r for r in self.wide(keys[0][0],P)}
        center=median([r['abs_dy'] for r in ref.values() if r['completed']])
        ok=[i for i in range(24) if all(g[i]['completed'] for g in groups) and ref[i]['completed']]
        if ok:
            i=min(ok,key=lambda i:(abs(ref[i]['abs_dy']-center),i))
        else:
            i=min(range(24),key=lambda i:(-min(g[i]['steps'] for g in groups),i))
        return dict(index=i,source=ref[i]['source'],median=center,common=len(ok),
                    ids=[g[i]['id'] for g in groups],fallback=not bool(ok))
    def choose_media(self):
        plans={'capacity':self.pick([('Normal',P),('Mild',P)]),
               'assist':self.pick([('Mild',a) for a in ALL[:4]])}
        if all([self.uni,self.look['Mild'],self.look['Mirrored']]):
            plans['context']=self.pick([(c,a) for c in ('Mild','Mirrored') for a in (self.uni,self.look[c])])
        else:
            plans['context']=self.pick([(c,a) for c in ('Mild','Mirrored') for a in (P,Y)])
            plans['context']['unavailable']=True
        fails=[r for r in self.rows if r['split']=='wide' and r['fall']]
        mid=median([r['seconds'] for r in fails])
        f=min(fails,key=lambda r:(abs(r['seconds']-mid),r['index'],CAP.index(r['cap']),ALL.index(r['ctl'])))
        plans['failure']=dict(ids=[f['id']],index=f['index'],source=f['source'],median=mid)
        put(O/'selection.json',plans,True)
        needs=sorted({u for q in plans.values() for u in q['ids']})
        selected={r['id']:r for r in self.rows if r['id'] in needs}
        put(O/'selected.json',selected,True)
        table(O/'media_inputs.csv',[dict(id=r['id'],host=r['host'],trace=r['trace_sha']) for r in selected.values()],True)
        print('media inputs',len(selected),'from B',sum(r['host']=='B' for r in selected.values()),flush=True)

if __name__=='__main__':
    study=Study()
    study.analyze()

