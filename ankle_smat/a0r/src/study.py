"""Paired closed-loop statistics. Keep all falls, report denominators, no treatment claims."""
from analyze import *
def avg(x):
    y=[i for i in x if i is not None]
    return float(np.mean(y)) if y else None
def med(x):
    y=[i for i in x if i is not None]
    return float(np.median(y)) if y else None
def fields(r):
    keys='cid index host version mode source reason complete strict fall first5 hard_human ankle_peak_deg hard_force finite in_bounds single_reset elapsed_s nsub speed_m_s forward_m lateral_m max_lateral_m activation_integral J_s_per_m both_5s alternating'.split()
    return dict(**{k:r[k] for k in keys},errors='|'.join(r['errors']),**{k:val for k,val in zip(LABELS,r['gait']['worst'] if r['gait'] else [None]*7)})
def group(c,r):
    assert len(r)==24
    f=[q for q in r if q['complete']];g=[q for q in r if q['strict']]
    assert all(a['gait'] for a in g)
    res=dict(cid=c,condition=C[c-1],total=len(r),completed=len(f),strict=len(g),fall=sum(a['fall'] for a in r),
             first5=sum(a['first5'] for a in r),human=sum(a['hard_human'] for a in r),device=sum(a['hard_force'] for a in r),
             numeric=sum(not a['finite'] for a in r),terrain=sum(not a['in_bounds'] for a in r),finish_speed=avg([x['speed_m_s'] for x in f]),
             finish_abs_end_y=avg([abs(x['lateral_m']) for x in f]),finish_max_abs_y=avg([x['max_lateral_m'] for x in f]),
             worst_abs_y=max((x['max_lateral_m'] for x in f),default=None),strict_burden=avg([x['J_s_per_m'] for x in g]))
    res.update({k:med([a['gait']['worst'][i] for a in g]) for i,k in enumerate(LABELS)})
    return res
def biomech(rows):
    records=[]
    for r in rows:
        for side in SIDE:
            d=dict(cid=r['cid'],index=r['index'],side=side,elapsed_s=r['elapsed_s'],strict=r['strict'])
            for k,v in r['side'][side].items():
                if isinstance(v,list):d[k+'_pos_J'],d[k+'_neg_J']=v
                else:d[k]=v
            records.append(d)
    table(E/'per_side.csv',records)
    tot=[]
    for c,s in itertools.product(range(1,9),SIDE):
        g=[d for d in records if d['cid']==c and d['side']==s]
        w=sum(d['elapsed_s'] for d in g)
        h=dict(cid=c,side=s,n=len(g),seconds=w,strict_n=sum(x['strict'] for x in g))
        for k in g[0]:
            if k in ('cid','index','side','elapsed_s','strict'):continue
            vals=[d[k] for d in g if d[k] is not None]
            if not vals:h[k]=None;continue
            if k=='active_min':h[k]=min(vals)
            elif k=='zero_avg':h[k]=sum((d[k] or 0.)*d['zero_s'] for d in g)/sum(d['zero_s'] for d in g)
            elif k in ('mean_N','active_mean','passive_mean','reference_N','human_mean_Nm','device_mean_Nm') or k.endswith('fraction'):
                h[k]=sum(d[k]*d['elapsed_s'] for d in g)/w
            elif k in ('hits','rom_steps','violations') or k.endswith(('_J','_Ns','_s')):h[k]=sum(vals)
            else:h[k]=max(vals)
        tot.append(h)
    table(E/'side_summary.csv',tot)
    return tot
def migration_full(by_idx,files):
    ref=read(T/'previous.json')['records'];cases=[]
    for i in range(24):
        x,y=[by_idx[c,i] for c in (1,2)]
        assert x['host']==y['host']
        fields_bad=[key for key in x['fields'] if x['fields'][key]!=y['fields'][key]]
        first=None;field=None
        if fields_bad:
            with np.load(files[1,i]) as f,np.load(files[2,i]) as g:
                for k in fields_bad:
                    a,b=f[k],g[k];n=min(len(a),len(b));ix=np.nonzero(a[:n]!=b[:n])[0]
                    step=int(ix[0]) if len(ix) else n
                    if first is None or step<first:first=step;field=k
        same=all(x[k]==y[k] for k in ('complete','strict','hard_human','hard_force','fall','nsub'))
        old=ref[i]
        cases.append(dict(index=i,role=x['host'],matches=same,initial=x['init_hash']==y['init_hash']==old['init_hash'],
          previous_match=all(x[k]==old[k] for k in ('nsub','strict','hard','fall')),
          speed_vs_original=x['speed_m_s']-old['speed_m_s'],y_vs_original=x['lateral_m']-old['lateral_m'],
          complete=x['complete'],strict=x['strict'],hard=x['hard_human'],field=field,first_s=None if first is None else first/50,
          fields_different='|'.join(fields_bad),act_hash=x['action_hash']==y['action_hash'],full_state=x['q_hash']==y['q_hash'] and x['v_hash']==y['v_hash']))
    table(E/'migration_full.csv',cases)
    x={k:sum(j[k] for j in cases) for k in ('matches','initial','previous_match','complete','strict','hard','act_hash','full_state')}
    x.update(field_divergence=[a['index'] for a in cases if a['fields_different']],peak_speed_delta=max(abs(t['speed_vs_original']) for t in cases),peak_y_delta=max(abs(t['y_vs_original']) for t in cases))
    put(E/'migration_full.json',x)
    return x
def select(by_idx):
    def rank(conditions,i):
        score=0.
        for c in conditions:
            eligible=[by_idx[c,j] for j in range(24) if by_idx[c,j]['complete']]
            if not eligible or not by_idx[c,i]['complete']:return 1e9
            score+=abs(by_idx[c,i]['speed_m_s']-med([r['speed_m_s'] for r in eligible]))/.03+abs(abs(by_idx[c,i]['lateral_m'])-med([abs(r['lateral_m']) for r in eligible]))
        return score
    choice={}
    for conds in [(4,5,6,7,8),(4,5,6,7),(4,5),(6,7),(8,),(7,),(5,),(3,),(2,)]:
        scores=sorted((rank(conds,i),i) for i in range(24))
        if scores[0][0]>=1e9:continue
        for c in conds:
            if c not in choice:choice[c]=scores[0][1]
    failure=sorted((r['elapsed_s'],c,i) for (c,i),r in by_idx.items() if r['fall'] and c in (5,8))
    if not failure:failure=sorted((r['elapsed_s'],c,i) for (c,i),r in by_idx.items() if r['fall'])
    return dict(selected=choice,fail=failure[0] if failure else None,method=P['selection'])
def aggregate():
    src=receipts('closed');assert len(src)==192
    batch={};files={};meta=[]
    for name,(r,f,j) in sorted(src.items()):
        i,c=r['index'],r['cid'];assert (c,i) not in batch and i in range(24) and c in range(1,9)
        batch[c,i]=r;files[c,i]=f
        assert r['reason'] in ('horizon','fall')
        meta.append(dict(cid=c,index=i,host=r['host'],file=str(f.relative_to(ROOT)),seconds=j['wall'],sha256=j['archive'],size=j['size'],
                    protocol=j['protocol'],model_XML=r['model']['xml'],action_sha=r['action_hash'],initial_sha=r['init_hash']))
    assert all(len({batch[c,i]['init_hash'] for c in range(1,9)})==1 for i in range(24))
    groups=[group(c,[batch[c,i] for i in range(24)]) for c in range(1,9)]
    flat=[fields(r) for r in batch.values()]
    table(E/'episodes.csv',flat);table(E/'groups.csv',groups);table(E/'trajectory_index.csv',meta)
    table(E/'focus.csv',[r for r in flat if r['index'] in (6,8,9,14)])
    sides=biomech(batch.values());migration=migration_full(batch,files)
    details=[];contrasts=[]
    for a,b in P['comparisons']:
        matched=[];both=0;lost=[];gained=[];failed=[];recovered=[]
        for i in range(24):
            x,y=batch[a,i],batch[b,i]
            speed_delta=y['speed_m_s']-x['speed_m_s']
            joint=x['strict'] and y['strict'];both+=joint
            if x['strict'] and not y['strict']:lost.append(i)
            if y['strict'] and not x['strict']:gained.append(i)
            if x['complete'] and not y['complete']:failed.append(i)
            if y['complete'] and not x['complete']:recovered.append(i)
            eligible=joint and abs(speed_delta)<=.03
            delta=y['J_s_per_m']-x['J_s_per_m'] if eligible else None
            if eligible:matched.append(delta)
            details.append(dict(left=a,right=b,index=i,joint_strict=joint,speed_delta_m_s=speed_delta,eligible=eligible,burden_BminusA=delta if eligible else 'NA'))
        contrasts.append(dict(left=a,right=b,both_strict=both,matched=len(matched),burden_BminusA=avg(matched) if matched else 'NA',
            median=med(matched) if matched else 'NA',lost=lost,gained=gained,new_fall=failed,recovered=recovered))
    table(E/'matched.csv',details);table(E/'pair_summary.csv',contrasts)
    selection=select(batch)
    put(E/'selection.json',selection)
    record=dict(groups=groups,pairs=contrasts,sides=sides,migration=migration,selection=selection,thresholds=target()['tol'],
        confirmed_contacts={k:sum(q['contacts'][k] for q in batch.values()) for k in ('ground-plane','terrain')},
        failures=sum(x['fall'] for x in groups),complete=sum(x['completed'] for x in groups),
        hosts={h:[i for i in range(24) if batch[1,i]['host']==h] for h in 'AB'})
    put(E/'closed.json',record)
    print('R5',[(g['cid'],g['completed'],g['strict'],g['human'],g['device']) for g in groups],migration,selection)
    return record
if __name__=='__main__':aggregate()
