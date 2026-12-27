"""Describe all human candidates without selecting any further policy."""
from c2common import R,H,get
from c2plots import write,export,np,plt

def starting_states(charts):
    d=R/'diagnostics'
    recs=get(d/'switch.json')
    assert all(v['old']['target']==1.25 for v in recs)
    valid=[v for v in recs if 'new' in v]
    summary=[];raw=[]
    for row in valid:
        for mode in ('old','new'):
            m=row[mode]
            vel=m['v'];a=np.asarray(m['act']);f=np.array(m['cuff_rl']).reshape(2,8)
            assert len(a)==26 and m['replay_max']==0. and m['target']==1.25
            raw.append(dict(mode=mode,source=row['source'],index=row['index'],vx=vel[0],vy=vel[1],vz=vel[2],
                a2=float(a@a),double_support=int(all(m['support'])),cuff_N=np.linalg.norm(f[:,:3],axis=1).mean(),
                gap_mm=max(m['gap_rl']),path_offset=m['initial_y']-m['line'],path_vy=m['path_speed'],
                obs_delta=m['path_reset_obs_delta']))
    for mode in ('old','new'):
        q=[v for v in raw if v['mode']==mode]
        summary.append(dict(generator=mode,n=len(q),double_support=sum(v['double_support'] for v in q),
          **{k:np.median([v[k] for v in q]) for k in ('vx','vy','vz','a2','cuff_N','gap_mm','path_offset','path_vy','obs_delta')}))
    write(charts/'takeovers.csv',raw);write(charts/'takeover-medians.csv',summary)
    phase=[]
    for name in ('baseline','legacy','current-old','current-current'):
        for m in (['passive','bare'] if name=='baseline' else ['passive']):
            z=[r for r in get(d/name/'summary.json') if r['mode']==m]
            c=[r for r in z if r['completed']]
            phase.append(dict(group=name,mode=m,attempts=24,generated=len(z),complete=len(c),
                  strict=sum(r['passed'] for r in z),speed_mean=np.mean([r['speed'] for r in c]),
                  drift_median=np.median([r['abs_dy'] for r in c]),speed_out=sum(not .81<=r['speed']<=.99 for r in c),
                  drift_out=sum(r['abs_dy']>1 for r in c)))
    write(charts/'initial-conditions.csv',phase)

def run():
    assert H=='A'
    charts=R/'charts'
    starting_states(charts)
    decision=get(R/'selection.json')
    arms=[get(R/'arms'/h/'records.json') for h in 'AB']
    baseline=[r for r in get(R/'diagnostics/baseline/summary.json') if r['mode']=='passive']
    rows={0:baseline}
    for arm in arms:
        for v in arm['dev']:rows.setdefault(v['trial'],[]).append(v)
    report=[]
    for i in sorted(rows):
        z=rows[i];assert len(z)==24 and {v['start_sha'] for v in z}=={v['start_sha'] for v in baseline}
        completed=[v for v in z if v['completed']]
        dist=[v for v in completed if v['abs_dy']>1]
        slow=[v for v in completed if abs(v['speed']-.9)>.09+1e-10]
        q=dict(trial=i,strict=sum(v['passed'] for v in z),complete=len(completed),early=sum(v['fall'] and v['seconds']<5 for v in z),
            mid=sum(v['fall'] and 5<=v['seconds']<20 for v in z),late=sum(v['fall'] and 20<=v['seconds'] for v in z),
            drift=len(dist),speed=len(slow),both=sum(v in dist for v in slow),
            gap=sum(v['gap']>50 for v in completed),alt_fail=sum(v['alt']<4 for v in completed),
            safety=sum(not v['hard'] or bool(v['hinge']) or (v['completed'] and v['gap']>50) for v in z),
            signed_drift=np.mean([v['dy'] for v in completed]) if completed else None,
            median_abs_drift=np.median([v['abs_dy'] for v in completed]) if completed else None,
            mean_speed=np.mean([v['speed'] for v in completed]) if completed else None,
            gained=sum(v['passed'] and not baseline[v['index']]['passed'] for v in z),
            lost=sum(not v['passed'] and baseline[v['index']]['passed'] for v in z))
        assert q['early']+q['mid']+q['late']+len(completed)==24
        assert q['strict']==11+q['gained']-q['lost']
        report.append(q)
    assert all(v['index']==i for i,v in enumerate(baseline))
    write(charts/'outcomes.csv',report)
    assert decision['passive']['passed']==sum(v['passed'] for v in rows[decision['trial']])
    fig,(ax,b)=plt.subplots(2,1,figsize=(11.4,7.1),sharex=True)
    ids=np.arange(len(report));acc=np.zeros(len(ids))
    for key,text,c in [('strict','Strict pass','#137d74'),('outside','90s outside limits','#e3b551'),
                      ('late','Fall at 20–90s','#e2885c'),('mid','Fall at 5–20s','#be5460'),('early','Fall before 5s','#762941')]:
        count=[r[key] if key!='outside' else r['complete']-r['strict'] for r in report]
        ax.bar(ids,count,bottom=acc,color=c,width=.76,label=text);acc+=count
    ax.set_yticks(range(0,25,4));ax.set_ylabel('Starts (of 24)')
    ax.axhline(22,ls='--',lw=1,color='#122e46')
    ax.legend(ncol=5,loc='lower left',bbox_to_anchor=(-.01,1.01),frameon=False,fontsize=9)
    for offset,k,title,c in [(-.26,'drift','Drift >1 m','#256284'),(0,'speed','Speed outside range','#c26729'),(.26,'gap','Cuff gap >50 mm','#762941')]:
        b.bar(ids+offset,[r[k] for r in report],color=c,width=.24,label=title)
    b.set_xticks(ids,['C1']+[str(r['trial']) for r in report[1:]])
    b.set_xlabel('Human PPO block number   /   same 24 development starts')
    b.set_ylabel('90s violations (overlap possible)')
    b.legend(loc='upper left',bbox_to_anchor=(-.01,1.17),frameon=False,ncol=3)
    for a in (ax,b):a.spines[['top','right']].set_visible(False);a.set_axisbelow(True);a.grid(axis='y',alpha=.18)
    fig.tight_layout(h_pad=1.3);export(fig,charts/'outcomes.png')
    print('accounted for',len(rows)*24,'start outcomes')
if __name__=='__main__':run()
