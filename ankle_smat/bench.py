"""Protocol A0. No gravity compensation, spooling past rest or physical model edits."""
from trials import *
import copy
D=A0/'evaluation'
HOLD=round(C['hold_s']/DT)

def tension(mount,span,request,stroke,fn):
    return fn(float(request),span_mm=span,rest_mm=mount.rest_mm,stroke_mm=stroke,dt_s=DT,
              cuff_rigid=mount.cuff_rigid,kb=mount.kb,pull_speed_mm_s=mount.pull_speed_mm_s,
              release_speed_mm_s=mount.release_speed_mm_s)

def hold(t,span,req,stroke,fn):
    for i in range(HOLD):
        row=tension(t,span,req,stroke,fn)
        stroke=row['stroke_mm']
        if i==0:first=stroke
        if not row['rate_limited']:return row,first,(i+1)*DT
    raise AssertionError('requested hold failed to settle')

def check(m,d,mounts,cmd,strokes,engine):
    delta,rows,end=engine.generalized_forces(m,d,mounts,cmd,stroke_mm=strokes,dt_s=DT)
    out=[]
    for t in mounts:
        r=rows[t.side]
        force=r['foot_force_N']
        arm=r['B_m']-d.xanchor[t.ankle]
        cross=np.cross(arm,force)@d.xaxis[t.ankle]
        proj=delta[m.jnt_dofadr[t.ankle]]
        pair=np.linalg.norm(force+r['shank_force_N'])
        if not np.isclose(np.linalg.norm(force),r['total_N'],atol=1.e-10):raise AssertionError('force norm')
        ok=(r['arm_m']<0 and (force@(r['A_m']-r['B_m'])>=0) and
            abs(cross-proj)<=max(C['moment_abs_Nm'],abs(cross)*C['moment_relative']) and pair<=C['pair_error_N'])
        out.append(dict(projected_Nm=proj,independent_Nm=cross,error_Nm=abs(cross-proj),
                        pair_N=pair,direction_and_moment_ok=ok))
    return out

def stance(m,an,degree):
    d=an.poses(m)[1]
    for s in 'rl':
        n='ankle_angle_'+s
        d.joint(n).qpos[0]=np.clip(np.radians(degree),*m.joint(n).range)
    mj.mj_forward(m,d)
    return d

def sweep():
    h,an=host();cfg=h.exosuit.read_config();fn=h.exosuit.tension
    m=an.assemble(cfg); mounts=an.bind_pair(m,cfg)
    rows=[];traces=[];pulses=[];sens=[]
    ref=C['targets_N']
    for degree in C['scans_deg']:
        d=stance(m,an,degree)
        for j,t in enumerate(mounts):
            span=t.geometry(d)['span_mm']
            deg=np.degrees(d.qpos[m.jnt_qposadr[t.ankle]])
            common=dict(side=t.side,nominal_deg=degree,actual_deg=deg,span_mm=span,L0_mm=t.rest_mm)
            history={}
            for order,targets in [('up',ref),('down',ref[::-1])]:
                prev=0.
                for req in targets:
                    independent,_,_=hold(t,span,req,0.,fn)
                    r,first,settle=hold(t,span,req,prev,fn)
                    cmd=np.zeros(2);cmd[j]=req
                    stroke=np.zeros(2);stroke[j]=r['stroke_mm']
                    audit=check(m,d,mounts,cmd,stroke,h.exosuit)[j]
                    rem,_,_=hold(t,span,0.,r['stroke_mm'],fn)
                    row=dict(**common,order=order,target_N=req,reset_mm=0.,prev_mm=prev,first_mm=first,
                        steady_mm=r['stroke_mm'],response_s=settle,actual_N=r['total_N'],error_N=r['total_N']-req,
                        reset_actual_N=independent['total_N'],residual_N=rem['total_N'],cap=r['total_N']>=100-1e-8,
                        stroke_cap=r['range_limited'],**audit)
                    history[order,req]=row;rows.append(row)
                    prev=r['stroke_mm']
            for req in ref:
                up,down=[history[o,req] for o in ['up','down']]
                up['hysteresis_N']=down['hysteresis_N']=down['actual_N']-up['actual_N']
            for high in C['pulse_N']:
                path=[];stroke=0.
                for req in [0,high,0]:
                    for _ in range(HOLD):
                        r=tension(t,span,req,stroke,fn)
                        stroke=r['stroke_mm']
                        path.append([req,r['total_N'],stroke,r['stroke_rate_mm_s'],r['passive_N'],r['cuff_mm'],r['slack_mm']])
                trace=np.array(path);traces.append(trace)
                down=trace[2*HOLD:]
                start=trace[HOLD-1,1];maxF=trace[2*HOLD-1,1]
                def delay(test):
                    return 0 if test[0] and maxF==start else (int(np.flatnonzero(test)[0])+1)*DT
                pulses.append(dict(**common,request_N=high,initial_N=start,initial_mm=0.,high_N=maxF,
                  peak_mm=trace[:,2].max(),residual_N=trace[-1,1],final_mm=trace[-1,2],
                  release_s=delay(down[:,1]<=start+1e-8),payout_s=delay(down[:,2]<=1e-8),
                  max_rate_mm_s=trace[:,3].max(),min_rate_mm_s=trace[:,3].min(),trace_id=len(traces)-1))
    table(D/'sweep.csv',rows);table(D/'release.csv',pulses)
    compressed(A0/'trajectories/release.npz',path=np.array(traces),
               col=np.array('req_N force_N stroke_mm rate_mm_s passive_N extension_mm slack_mm'.split()))
    for key,levels in [('default',[None]),('cuff_rigid',[True]),('kb',[3.2,4.8]),('heel_offset_mm',[11,31]),
                       ('pull_speed_mm_s',[100,600]),('release_speed_mm_s',[100,800])]:
        for val in levels:
            c=copy.deepcopy(cfg)
            if key=='cuff_rigid':c['tunable'][key]=val
            elif key=='heel_offset_mm':c['tunable'][key]['value']=dict(R=val,L=val)
            elif key!='default':c['tunable'][key]['value']=val
            for t in an.bind_pair(m,c):
                for degree in C['scans_deg']:
                    span=t.geometry(stance(m,an,degree))['span_mm']
                    zero,_,_=hold(t,span,0.,0.,fn)
                    hi,_,rise=hold(t,span,100.,0.,fn)
                    rem,_,fall=hold(t,span,0.,hi['stroke_mm'],fn)
                    sens.append(dict(side=t.side,deg=degree,change=key,level=val,rest_mm=t.rest_mm,span_mm=span,
                         min_N=zero['total_N'],max_N=hi['total_N'],stroke_mm=hi['stroke_mm'],rise_s=rise,
                         release_s=fall,residual_N=rem['total_N']))
    table(D/'sensitivity.csv',sens)
    assert len(rows)==168 and len(pulses)==28
    results=dict(angles=sorted(set(t['actual_deg'] for t in rows)),cells=len(rows),pulses=len(pulses),
        ok=all(t['direction_and_moment_ok'] for t in rows),
        max_error_Nm=max(t['error_Nm'] for t in rows),pair_N=max(t['pair_N'] for t in rows),
        max_hysteresis_N=max(abs(t['hysteresis_N']) for t in rows),
        max_release_ms=1000*max(t['release_s'] for t in pulses),
        max_payout_ms=1000*max(t['payout_s'] for t in pulses),
        max_final_mm=max(t['final_mm'] for t in pulses))
    for j,t in enumerate(mounts):
        def neutral_load(x):
            L=t.geometry(stance(m,an,x))['span_mm']
            return tension(t,L,0.,0.,fn)['total_N']
        lo,hi=0.,19.99
        for _ in range(45):
            mid=(lo+hi)/2
            if neutral_load(mid)<100:lo=mid
            else:hi=mid
        results[t.side]=dict(rest_mm=t.rest_mm,cap_deg=hi,
          bounds={str(a):[min(g['actual_N'] for g in rows if g['side']==t.side and g['nominal_deg']==a),
                          max(g['actual_N'] for g in rows if g['side']==t.side and g['nominal_deg']==a)] for a in C['scans_deg']})
    put(D/'bench.json',results)
    print('static',results)

def run_trace(t,span,cmd,fn):
    out=np.empty((len(span),2));stroke=0.
    for i,s in enumerate(span):
        r=tension(t,s,cmd[i],stroke,fn);stroke=r['stroke_mm']
        out[i]=r['total_N'],stroke
    return out

def moving():
    h,an=host();cfg=h.exosuit.read_config();fn=h.exosuit.tension
    m=an.assemble(cfg);mounts=an.bind_pair(m,cfg)
    for idx in read(A0/'configs/splits.json')['wide']['short']:
        p,zp=paths('passive',idx)
        if read(p)['summary']['nsub']==108000:break
    if sha(zp)!=read(p)['sha256']:raise ValueError('source drift')
    probe=[];grid=[];measures=[];dump={}
    with np.load(zp) as arc:
        z=arc['physics'];hits=arc['hit']
    n=len(z)
    for j,t in enumerate(mounts):
        span=z[:,j,9]
        events=np.flatnonzero(hits[:,j])*24
        phase=np.full(n,-1.);cycle=np.full(n,-1)
        # Offline counterfactual replay only. Never expose these labels to the policy.
        for b,e in zip(events[:-1],events[1:]):
            if b>=12000 and .55<=(e-b)*DT<=1.8:
                phase[b:e]=np.arange(e-b)/(e-b);cycle[b:e]=b
        valid=phase>=0
        a,end=C['phase_fraction'];mid=(a+end)/2
        up=(phase>=a)&(phase<mid);down=(phase>=mid)&(phase<end)
        sweep=[]
        for req in C['targets_N']:
            path=run_trace(t,span,np.full(n,req),fn)
            sweep.append(path)
            probe.append(dict(side=t.side,target_N=req,min_N=path[:,0].min(),max_N=path[:,0].max(),
                 mean_N=path[:,0].mean(),saturated=(path[:,0]>=100-1e-8).mean(),
                 mean_error_N=path[:,0].mean()-req,initial_stroke_mm=0.,max_mm=path[:,1].max()))
        sweep=np.array(sweep)
        noise=float(np.abs(sweep[0,:,0]-z[:,j,7]).max())
        cutoff=max(1.,C['noise_ratio_gt']*noise)
        assert noise<1e-7
        capacity=sweep[-1,:,0]-sweep[0,:,0]
        for k in range(20):
            region=valid&(phase>=k/20)&(phase<(k+1)/20)
            grid.append(dict(side=t.side,lo_pct=5*k,hi_pct=5*k+5,n=region.sum(),
              lost_frac=np.mean(capacity[region]<cutoff),mean_min_N=sweep[0,region,0].mean(),
              median_range_N=np.median(capacity[region]),max_range_N=np.max(capacity[region])))
        trials=[]
        for amp in C['pulse_N']:
            on=run_trace(t,span,amp*up,fn)
            stay=run_trace(t,span,amp*(up|down),fn)
            rise=on[:,0]-sweep[0,:,0];fall=stay[:,0]-on[:,0]
            starts=np.unique(cycle[valid])
            for b in starts:
                ids=cycle==b;u=rise[ids&up].max();f=fall[ids&down].max()
                trials.append(dict(side=t.side,cycle=int(b),target_N=amp,rise_N=u,fall_N=f,
                  passed=bool(min(u,f)>=C['amplitude_min_N'] and min(u,f)>C['noise_ratio_gt']*noise)))
            dump[f'{t.side}_{amp}']=np.stack([on,stay])
        for amp in C['pulse_N']:
            x=[r for r in trials if r['target_N']==amp]
            print('cycle response',t.side,amp,sum(r['passed'] for r in x),len(x))
        primary=[r for r in trials if r['target_N']==100]
        both=sum(r['passed'] for r in primary)
        measures.append(dict(side=t.side,noise_N=noise,cycles=len(primary),both=both,
            window_loss_frac=float((capacity[up|down]<cutoff).mean()),repeat=both>=2,
            max_paired_N=max(min(r['rise_N'],r['fall_N']) for r in primary),
            median_paired_N=np.median([min(r['rise_N'],r['fall_N']) for r in primary])))
        dump[t.side+'_phase']=phase;dump[t.side+'_sweep']=sweep
        table(D/f'cycle_response_{t.side}.csv',trials)
    compressed(A0/'trajectories/same_path.npz',**dump)
    table(D/'phase_loss.csv',grid);table(D/'moving_sweep.csv',probe)
    put(D/'moving.json',dict(mode='passive',index=idx,sha256=sha(zp),response=measures,ok=all(x['repeat'] for x in measures)))
    print(measures)
if __name__=='__main__':
    with lock(ROOT/'ops/locks/bench'):
        preflight();sweep();moving()
