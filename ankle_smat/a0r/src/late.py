"""Supplementary offline timing probe; never replaces G5 or the predeclared bins."""
from analyze import *
from study import med
import csv
from mechanics import setup,measure
def calculate(v,key):
    src=receipts('dynamic')
    with np.load(src['dynamic-'+v+'-'+key+'-zero'][1]) as z:
        phase=z['phase'];zero=z['data']
    with np.load('inputs/'+key+'.npz') as z:q=z['q']
    m,d,mt,ex=setup(v);traces=[];rows=[];idx=0
    j=0
    for st in np.flatnonzero(phase[:,0]==0):
        end=st+1
        while end<len(phase) and phase[end,0]>0:end+=1
        a,b,c=st+np.searchsorted(phase[st:end,0],[.8,.875,.95])
        state=ex.reset_stroke()
        if v=='14':state[:,1]=state[:,2]=zero[a-1,:,N['cuff_mm']]
        arm=lambda values:np.array(values,dtype=float)
        hold=arm([100,0]);release=arm([0,0])
        first=idx
        for i in range(a,end):
            if i==b:released=state.copy()
            state,h=measure(v,m,d,mt,state,q[i],q[i+1],hold if i<c else release,DT)
            if i>=b:released,r=measure(v,m,d,mt,released,q[i],q[i+1],release,DT)
            else:r=h
            traces.append([i,phase[i,0],zero[i,0,2],h[0][2],r[0][2],r[0][3],r[0][4],r[0][8],h[0][6],r[0][6],max(h[0][23],r[0][23]),max(h[0][24],r[0][24]),max(h[0][25],r[0][25])])
            idx+=1
        z=np.array(traces[first:]);inc=z[:b-a,3]-z[:b-a,2];unload=z[b-a:c-a,3]-z[b-a:c-a,4]
        z=z[b-a:];tol=np.maximum(.5,.02*abs(z[:,2]))
        rows.append(dict(version=v,path=key,side='R',start=st,at80=int(a),at875=int(b),at95=int(c),rise_N=max(0.,inc.max()),release_N=max(0.,unload.max()),
                at95_interaction_N=z[c-b,4],at95_passive_reference_N=z[c-b,2],residual_N=z[c-b,4]-z[c-b,2],
                return_ms=t_return(z[:,4],z[:,2],tol)))
    traces=np.array(traces)
    assert np.all(traces[:,-3:]<=[.1,.05,.01])
    npz=E/f'late-{v}-{key}.npz'
    compressed(npz,data=traces,col=np.array('tick phase zero_N hold_N release_N active_N passive_N stroke_mm tau_hold_Nm tau_release_Nm err_N err_Nm pair_N'.split()))
    table(npz.with_suffix('.csv'),rows)
    summarize(v,key)
def summarize(v,key):
    npz=E/f'late-{v}-{key}.npz'
    with np.load(npz) as f:traces=f['data']
    with open(npz.with_suffix('.csv')) as f:
        rows=[{k:float(row[k]) if row[k] else None for k in ('rise_N','release_N','at95_interaction_N','residual_N','return_ms')}for row in csv.DictReader(f)]
    put(npz.with_suffix('.json'),dict(version=v,path=key,n=len(rows),both=sum(min(r['rise_N'],r['release_N'])>=1. for r in rows),
       release_N=med([r['release_N'] for r in rows]),return_ms=med([r['return_ms'] for r in rows]),at95_N=med([r['at95_interaction_N'] for r in rows]),
       delta_at95_N=med([r['residual_N'] for r in rows]),errors=traces[:,-3:].max(axis=0),trace=sha(npz)))
if __name__=='__main__':calculate(*sys.argv[1:])
