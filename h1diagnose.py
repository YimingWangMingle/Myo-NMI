"""Offline trace diagnostics. The policy and the 24-source evaluation are never re-run here."""
import os,sys
from pathlib import Path
import numpy as np
from h1bridge import digest,read,put,stamp
R=Path(os.environ['RUN'])
def median(x):
    return float(np.median(x)) if len(x) else None
def summary(folder):
    rows=read(folder/'summary.json')
    assert sorted(q['index'] for q in rows)==list(range(24))
    with np.load(R/'starts/wide.npz') as z:
        ticks=z['tick'];starts=z['start'];period=z['end']-starts
        assert all(z['source'][r['index']]==r['source'] for r in rows)
    phase_bias=[];phase_abs=[];right_period=[];stride_speed=[];same_tick=[]
    byside={-1:[],1:[]};stance=[];gaps=[];cadence=[[],[]];stride=[];errors=[];segments=[]
    for r in rows:
        f=folder/('passive-%02d'%r['index'])/'trace.npz'
        assert digest(f)==r['trace_sha']
        with np.load(f) as z:
            p=z['pose'];fe=z['feet'].astype(int);a=z['human_in'];g=z['interval'][:,1:3]
        n=len(a)
        assert np.all(a[:,64]==1.25) and n+1==len(p)
        dy=p[:,1]-p[0,1]
        if a.shape[1]>=66:np.testing.assert_allclose(np.tanh(dy[:-1]),a[:,65],atol=2e-6)
        if a.shape[1]==69:
            v=a[:,68]
            np.testing.assert_array_equal(v,(np.arange(n)>=50))
            delta=p[50:n,:2]-p[:max(0,n-50),:2]
            h=np.arctan2(delta[:,1],np.maximum(.45,delta[:,0]))
            assert not a[:50,67].any()
            if n>50:errors.append(float(np.abs(a[50:,67]-h).max()))
        for i in range(50,n-50,50):
            if abs(dy[i])>.15:
                sign=int(np.sign(dy[i]))
                byside[sign].append(float(sign*(dy[i+50]-dy[i])))
        for foot in (0,1):
            # Match starts_bank's four unloaded samples and 18-tick refractory interval.
            k=[];unloaded=0
            for tick,on in enumerate(fe[:,foot],1):
                if not on:
                    unloaded+=1;continue
                if unloaded>=4 and (not k or tick-k[-1]>=18):k.append(tick)
                unloaded=0
            k=np.asarray(k,dtype=int)
            if foot==0 and len(k)>=2:
                i=r['index']
                length=np.diff(k)
                step_phase=((ticks[i]-starts[i]+k)/period[i]+.5)%1.-.5
                phase_bias.append(float(step_phase[0]))
                phase_abs.extend(abs(step_phase[:5]))
                right_period.append(float(np.median(length)-period[i])/50)
                stride_speed.append(float(np.median(np.diff(p[k,0])*50/length)))
                same_tick.append(float(period[i]/50))
            valid=(np.diff(k)>=20)&(np.diff(k)<=100)
            dt=np.diff(k)[valid]/50
            cadence[foot].extend(dt)
            stride.extend(np.diff(dy[k])[valid]/dt)
        peak=np.unravel_index(g.argmax(),g.shape)
        gaps.append((float(g.max()),float((peak[0]+1)/50),int(peak[1]),int(r['index'])))
        if r['fall']:stance.append((int(r['stride_fraction']*6),int(2*fe[0,0]+fe[0,1]),float(r['seconds'])))
        segments.append([float(dy[min(n,s*50)]) if s*50<=n else None for s in (5,20,60,90)])
    s=dict(at=stamp(),weight=rows[0]['human'],target_feature=1.25,goal=.90,
        right_first_bias=median(phase_bias),right_abs_phase5=median(phase_abs),
        source_stride_s=median(same_tick),right_period_delta_s=median(right_period),vx_stride=median(stride_speed),
        heading_error_max=max(errors,default=None),stance_at_start_falls=stance,
        median_dy=[median([q[i] for q in segments if q[i] is not None]) for i in range(4)],
        # Positive values indicate further outward movement on that side.
        outward={str(k):dict(n=len(v),mps=float(np.mean(v)) if v else None) for k,v in byside.items()},
        stride_vy=median(stride),stride_time_s=[median(d) for d in cadence],gap_peaks=sorted(gaps,reverse=True)[:4])
    if errors:assert max(errors)<2.e-6
    put(folder/'signals.json',s)
    return s
if __name__=='__main__':
    d=R/sys.argv[1]
    s=summary(d)
    print('feature',s['target_feature'],'bearing max error',s['heading_error_max'],'outward',s['outward'],
          'stride',s['stride_time_s'],'gap',s['gap_peaks'][0])
