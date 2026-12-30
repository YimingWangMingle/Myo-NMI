"""Aggregate only verified receipts. Offline counterfactual traces stay separate from walking tests."""
from base import *
from mechanics import MC,N
import itertools
from collections import defaultdict
E=ROOT/'evaluation';E.mkdir(exist_ok=True)
PH=sha('protocol.yaml')
orig=lambda h:ROOT/'servers'/h/'private/A0-R'/ROOT.name
def receipts(k):
    r={}
    for h in 'AB':
        verified=read('logs/verified-'+h+'.json')
        for name,val in verified.items():
            if not name.startswith(k+'-'):continue
            assert name not in r,name
            p=orig(h)/'out'/PH/(name+'.json');j=read(p)
            assert j['protocol']==PH and j['lock']==sha('lock.json') and j['role']==h and val['record']==sha(p) and val['data']==j['archive']
            assert j['weights']==sha(T/'latest.npz') and j['training_steps']==0
            r[name]=(j['result'],p.with_suffix('.npz'),j)
    return r
def check_migration():
    src=receipts('migration')
    assert len(src)==48,len(src)
    rows=[]
    for i in range(24):
        (a,f,A),(b,g,Bb)=[src[f'migration-{v}-{i:02}'] for v in ['11','14']]
        assert A['role']==Bb['role']
        r=dict(index=i,role=A['role'],first_difference='none',time_s=None)
        with np.load(f) as x,np.load(g) as y:
            for name in x.files:
                r[name]=float(np.max(abs(x[name]-y[name])))
                if r['first_difference']=='none' and r[name]>0:
                    r.update(first_difference=name,time_s=.02 if name.endswith('20') else .1 if name.endswith('100') else 0.)
        r['initial_exact']=not any(r[k] for k in ('qpos','qvel','act','ctrl','sensors','grf','obs','warm','contact','constraints'))
        rows.append(r)
    a=dict(n=len(rows),identical=sum(r['initial_exact'] for r in rows),**{key:max(r[key] for r in rows) for key in ['action','q20','v20','act20','q100','v100']})
    table(E/'migration.csv',rows);put(E/'migration.json',a);print('R2 first period',a)
    return a
def results(y,j):
    x=y[:,j,:]
    return {k:x[:,i] for i,k in enumerate(MC)}
def delay(x,mask):
    t=np.flatnonzero(mask)
    return (int(t[0])+1)/1.2 if len(t) else None
def t_return(x,y,eps):
    t=np.flatnonzero(abs(x-y)>eps)
    i=int(t[-1])+1 if len(t) else 0
    return (i+1)/1.2 if i<len(x) else None
def static_results():
    src=receipts('static');assert len(src)==16,len(src)
    sweep=[];steps=[];gates=[];parts=[]
    for name,(r,f,_) in sorted(src.items()):
        v=r['v'];gates.append(dict(task=name,**r['audit']))
        with np.load(f) as z:
            y=z['data'];assert list(z['columns'])==MC
        for j,s in enumerate(SIDE):
            last={};hist={};baselines={}
            for a in r['segments']:
                trial=a['trial'];n=a['step'];u=a['request'];x=results(y[a['start']:a['end']],j)
                def avg(k):return float(np.mean(x[k][-240:]))
                F=x['total_N'];A=x['active_N'];pas=x['passive_N'];lim=A if v=='14' else F
                if n==0:baselines[trial]=avg('total_N')
                zero=baselines[trial]
                y0=last.get(trial,zero);y1=avg('total_N');last[trial]=y1
                d=y1-y0
                exc=(F-y0)/d if abs(d)>1e-6 else None
                direction='up' if n<6 else 'down'
                delta=None
                if trial=='sweep':
                    if direction=='up':hist[u]=y1
                    elif u in hist:delta=y1-hist[u]
                releasetest=u==0 and n>0 and max(y0-zero,hist.get(100.,0.)-zero if trial=='sweep' else 0.)>1e-6
                eps=max(.5,.02*abs(zero))
                row=dict(version=v,side=s,nominal=r['angle'],angle_deg=r['actual_deg'][j],rest_mm=r['rest'][j],span_mm=avg('span_mm'),
                    trial=trial,step=n,dir=direction if trial=='sweep' else ['pre','on','off'][n],requested_N=u,seconds=len(F)*DT,stable=a['stable'],
                    F_N=y1,active_N=avg('active_N'),passive_N=avg('passive_N'),reference_N=avg('reference_N'),baseline_N=zero,
                    torque_Nm=avg('torque_Nm'),cuff_mm=avg('cuff_mm'),stroke_mm=avg('stroke_mm'),slack_mm=avg('slack_mm'),
                    error_N=avg('active_N' if v=='14' else 'total_N')-u,hysteresis_N=delta,peak_N=F.max(),max_stroke_mm=x['stroke_mm'].max(),
                    at_cap_fraction=(lim>=100-1e-8).mean(),range_fraction=x['range_limit'].mean(),speed_fraction=x['rate_limit'].mean(),force_limit_fraction=x['force_limit'].mean(),
                    t10_ms=delay(F,exc>=.1) if exc is not None else None,t90_ms=delay(F,exc>=.9) if exc is not None else None,
                    release_check=releasetest,return_tolerance_N=eps,return_delta_N=y1-zero if not u else None,return_ok=(abs(y1-zero)<=eps and a['stable']) if releasetest else None,
                    return_ms=t_return(F,zero,eps) if releasetest else None,payout_ms=t_return(x['stroke_mm'],0.,1e-8) if n and not u else None,
                    motor_J=x['motor_J'].sum(),bone_J=x['bone_J'].sum(),storage_J=x['delta_storage_J'].sum(),recoil_J=x['spring_return_J'].sum(),
                    loss_J=x['loss_J'].sum(),extra_cap_area_J=x['cap_extra_J'].sum(),preload_J=x['initial_U_J'][0],offset=a['start'],end=a['end'],trace=name)
                (sweep if trial=='sweep' else steps).append(row)
                parts.append(row)
    table(E/'static.csv',sweep);table(E/'step.csv',steps);table(E/'static_validation.csv',gates)
    assert len(steps)==192 and len(sweep)==352
    check=[r for r in parts if r['release_check'] and r['version']=='14']
    x=dict(cells=len(parts),unstable=sum(not r['stable'] for r in parts),release_n=len(check),return_ok=sum(bool(r['return_ok']) for r in check),
           max_return_N=max(abs(r['return_delta_N']) for r in check),release_max_ms=max(r['return_ms'] or 0 for r in check),
           onset_max_ms=max(r['t90_ms'] or 0 for r in steps if r['version']=='14' and r['dir']=='on'),
           max_hysteresis=max(abs(r['hysteresis_N'] or 0) for r in sweep),install=[r['passive_N'] for r in sweep if r['nominal']=='stand' and r['version']=='14' and not r['step']],
           install_max=[r['F_N'] for r in sweep if r['nominal']=='stand' and r['version']=='14' and r['step']==5])
    put(E/'static.json',x);print('R3',x);return gates,x
def signed(a):return float(a.clip(min=0).sum()),float(a.clip(max=0).sum())
def dynamic_results():
    src=receipts('dynamic');conv=receipts('converge')
    assert len(src)==28 and len(conv)==8,(len(src),len(conv))
    audits=[];bins=[];capacity=[];cycle=[];release=[];stats=[];energy=[];conv_table=[]
    for v,key in itertools.product(('11','14'),('A0','A56')):
        fp={};profile={};times={};angle={}
        for prof in P['dynamic']['profiles']:
            task='-'.join(('dynamic',v,key,prof));r,f,j=src[task]
            audits.append(dict(task=task,**r['audit']))
            with np.load(f) as file:
                if prof=='repeat':
                    fp['repeat']=file['force'];continue
                assert list(file['columns'])==MC
                data=file['data'];phase=file['phase']
            fp[prof]=data[:,:,2].copy()
            for h,side in enumerate(SIDE):
                z=results(data,h);ph=phase[:,h]
                base=dict(version=v,path=key,side=side,profile=prof)
                net=r['net'][h]
                err=z['motor_J']-z['bone_J']-z['delta_storage_J']-z['loss_J']
                energy.append(dict(**base,**net,interface_return_J=z['spring_return_J'].sum(),peak_imbalance_J=abs(err).max(),
                    ideal_residual_J=(z['motor_J']-z['boundary_J']-z['delta_storage_J']-z['loss_J']).sum(),
                    motor_pos_J=signed(z['motor_J'])[0],motor_neg_J=signed(z['motor_J'])[1],heel_pos_J=signed(z['heel_work_J'])[0],heel_neg_J=signed(z['heel_work_J'])[1],
                    upper_J=z['upper_work_J'].sum()))
                if prof=='zero':
                    for div in (1,2,4):
                        if div==1:arr4=[net[t] for t in ('applied_J','boundary_J','delta_U_J','loss_J')]
                        else:arr4=conv[f'converge-{v}-{key}-{div:02}'][0]['sides'][h]
                        b,bd,du,l=arr4
                        conv_table.append(dict(**base,hz=1200*div,bone_J=b,exact_boundary_J=bd,storage_J=du,loss_J=l,
                                        residual_J=-(b+du+l),boundary_residual_J=-(bd+du+l),unaccounted_positive_J=max(0.,b+du)))
                limit=z['active_N' if v=='14' else 'total_N']>=100-1e-8
                for i in range(20):
                    sel=(ph>=i/20)&(ph<(i+1)/20)
                    pos,neg=signed(z['bone_J'][sel]);up,dn=signed(z['motor_J'][sel])
                    bins.append(dict(**base,lo_pct=5*i,hi_pct=5*(i+1),samples=int(sel.sum()),
                        **{k:float(z[k][sel].mean()) for k in ('command_N','active_N','total_N','passive_N','reference_N','torque_Nm','stroke_mm','cuff_mm','overload_N')},
                        peak_N=z['total_N'][sel].max(),cap_s=limit[sel].sum()*DT,cap_fraction=limit[sel].mean(),rate_limited_s=z['rate_limit'][sel].sum()*DT,
                        force_limited_s=z['force_limit'][sel].sum()*DT,zero_residual_Ns=z['total_N'][sel&(z['command_N']==0)].sum()*DT,
                        bone_pos_J=pos,bone_neg_J=neg,drive_pos_J=up,drive_neg_J=dn,loss_J=z['loss_J'][sel].sum()))
            del z,data
        for h,s in enumerate(SIDE):
            base=dict(version=v,path=key,side=s)
            ph=phase[:,h];zero=fp['zero'][:,h];noise=np.max(abs(zero-fp['repeat'][:,h]));cut=max(1,10*noise)
            maxdiff=fp['capacity'][:,h]-zero
            for i in range(20):
                sel=(ph>=i/20)&(ph<(i+1)/20)
                capacity.append(dict(**base,lo_pct=i*5,hi_pct=i*5+5,n=int(sel.sum()),noise_N=noise,cut_N=cut,under_fraction=np.mean(maxdiff[sel]<cut),
                   baseline_mean_N=zero[sel].mean(),median_range_N=np.median(maxdiff[sel]),min_range_N=maxdiff[sel].min(),max_range_N=maxdiff[sel].max()))
            hold=fp['hold'][:,h];off=fp['release'][:,h]
            starts=np.flatnonzero(ph==0)
            values=[]
            for start in starts:
                k=start+1
                while k<len(ph) and ph[k]>0:k+=1
                a=start+np.searchsorted(ph[start:k],.30);b=start+np.searchsorted(ph[start:k],.425);c=start+np.searchsorted(ph[start:k],.55)
                rise=max(0.,float(np.max(hold[a:b]-zero[a:b])));fall=max(0.,float(np.max(hold[b:c]-off[b:c])))
                assert np.max(abs(hold[a:b]-off[a:b]))<1e-7
                r0=hold[a:b]-zero[a:b];r1=hold[b:c]-off[b:c];val=min(rise,fall)
                values.append(val)
                tol=np.maximum(.5,.02*abs(zero[b:k]))
                settle=t_return(off[b:k],zero[b:k],tol)
                cycle.append(dict(**base,start=start,end=k,up=a,release=b,exit=c,noise_N=noise,threshold_N=cut,increase_N=rise,decrease_N=fall,
                    amplitude_N=val,passed=val>=cut,onset_ms=delay(r0,r0>=cut),unload_ms=delay(r1,r1>=cut),return_ms=settle,
                    release_peak_N=off[b:c].max(),residual_at55_N=off[c]-zero[c],phase40_peak_N=fp['phase'][a:c,h].max()))
            y=np.asarray(values);target=(ph>=.30)&(ph<.55);late=(ph>=.8)&(ph<.95)
            by=[a for a in cycle if all(a[k]==b for k,b in base.items())]
            stat=dict(**base,n=len(values),passed=int(sum(y>=cut)),noise=noise,cut=cut,median=float(np.median(y)),minimum=y.min(),
                pass_fraction=float(np.mean(y>=cut)),late_under=float(np.mean(maxdiff[late]<cut)),late_zero=float(np.mean(zero[late])),
                under_in_target=float(np.mean(maxdiff[target]<cut)),zero_peak=zero.max(),zero_mean=zero.mean(),hold_peak=hold.max(),
                zero_total_over100=int((zero>100.01).sum()),const_total_peak=fp['constant'][:,h].max(),uncontrollable_bins=[a['lo_pct'] for a in capacity if all(a[k]==b for k,b in base.items()) and a['under_fraction']>0],
                **{field:float(np.median([a[field] for a in by if a[field] is not None])) if any(a[field]!=None for a in by) else None for field in ('onset_ms','unload_ms','return_ms')})
            stats.append(stat)
    for suffix,rows in [('phase_bins',bins),('controllability',capacity),('cycles',cycle),('energy',energy),('convergence',conv_table),('dynamic_validation',audits),('dynamic',stats)]:
        table(E/(suffix+'.csv'),rows)
    put(E/'dynamic.json',stats);print('R4',[(r['path'],r['version'],r['side'],r['passed'],r['n'],round(r['median'],3),round(r['late_under'],4)) for r in stats])
    return audits,stats,conv_table
if __name__=='__main__':
    for arg in sys.argv[1:]:{'R2':check_migration,'R3':static_results,'R4':dynamic_results}[arg]()
