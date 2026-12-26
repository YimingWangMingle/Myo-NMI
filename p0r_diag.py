"""Development-only P0 replay and geometric diagnostics. Never open blind data."""
from p0r_auto import *
import p0 as sim
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import csv
old=Path(os.environ['PREV'])
base=Path(os.environ['PREBASE'])
R=root()
rep=R/'reports'
def gait(d,plot,tag):
    m=get(d/'metrics.json')
    assert m['trace_sha']==sha(d/'trace.npz')
    with np.load(d/'trace.npz') as a:
        x=a['pose']; f=a['feet'].astype(int);y=a['heels'][:,:,1];t=a['time']
        F=a['loads'];cmd=a['cmd']
        assert abs(x[-1,1]-x[0,1]-m['dy'])<1e-8
        assert (a['capacity']==1).all() and (a['human_in'][:,64]==np.float32(m['speed_input'])).all()
    pos=x[:,:2]-x[0,:2]
    hit=np.where(np.diff(f,axis=0)>0)
    j=int(hit[0][5]+1) if len(hit[0])>=6 else None
    def angle(v):return np.arctan2(v[1],v[0])
    phi=angle(pos[j]) if j else None
    rel=turn=None
    if j:
        rel=pos[-1,1]*np.cos(phi)-pos[-1,0]*np.sin(phi)
        if len(hit[0])>=12:
            z=angle(pos[-1]-pos[hit[0][-6]+1])-phi
            turn=np.degrees(np.arctan2(np.sin(z),np.cos(z)))
    if plot:
        fig,ax=plt.subplots(3,2,figsize=(11,7),layout='constrained')
        fig.suptitle(tag+'   /   '+('fall' if m['fall'] else 'completed')+'   /   %.2f s'%t[-1])
        ax[0,0].plot(*pos.T);ax[0,0].axhspan(-1,1,color='#d2eddf');ax[0,0].set(xlabel='World X (m)',ylabel='World Y (m)')
        ax[0,1].plot(t,np.degrees(np.unwrap(x[:,3])-x[0,3]));ax[0,1].set(ylabel='Pelvis yaw change (deg)')
        for i,col in enumerate(['#076b8f','#bb5504']):
            a=hit[0][hit[1]==i]+1
            ax[1,0].scatter(t[a],y[a,i]-x[0,1],s=6,c=col)
            ax[1,1].step(t[:-1],f[:,i]+i*1.2,c=col)
            if F.size:ax[2,0].plot(t[:-1],np.linalg.norm(F[:,8*i:8*i+3],axis=1),color=col,lw=.5)
        ax[1,0].set(ylabel='Heel Y at contact (m)')
        ax[1,1].set(ylabel='Right / left contact',xlim=(0,min(t[-1],5)))
        ax[2,0].set(ylabel='Strap resultant (N)',xlabel='Time (s)')
        ax[2,1].plot(t,x[:,2]);ax[2,1].set(xlabel='Time (s)',ylabel='Height (m)',xlim=(max(0,t[-1]-5),t[-1]))
        fig.savefig(rep/(tag+'.png'),dpi=100);plt.close(fig)
    return dict(tag=tag,source=m['source'],mode=m['mode'],input=m['speed_input'],seconds=m['seconds'],speed=m['speed'],
        dy=m['dy'],peak=m['peak_dy'],yaw=m['yaw_change_deg'],initial_travel_deg=np.degrees(phi) if j else None,
        motion_relative_y=rel,turn_deg=turn,fall=m['fall'],old=m['old'],passed=m['passed'])
def waterfall(rows):
    by={}
    for m in rows:
        failures=[]
        if not m['completed']:failures.append('incomplete')
        if not .81<=m['speed']<=.99:failures.append('speed')
        if m['alt']<4:failures.append('contact')
        if not m['hard'] or m['hinge'] or (m['gap'] or 0)>50:failures.append('equipment')
        if m['abs_dy']>1:failures.append('dy')
        by.setdefault(m['mode'],[]).append((m,failures))
    out={}
    for k,z in by.items():
        out[k]=dict(total=len(z),stages=[sum(bool(m[q]) for m,_ in z) for q in ('completed','old','passed')],
            causes={q:sum(q in f for _,f in z) for q in ('incomplete','speed','contact','equipment','dy')},
            overlap=sum(len(f)>1 for _,f in z),sets={q:sum('+'.join(f)==q for _,f in z) for q in set('+'.join(y) for _,y in z)},
            fall_bins=[sum(m['fall'] and l<=m['seconds']<u for m,_ in z) for l,u in [(0,5),(5,30),(30,60),(60,90.01)]])
    return out
def main():
    h=sim.HOST
    modes=['bare','passive'] if h=='A' else ['nominal','context']
    rows=[]
    for name in ['baseline','show']:
        for mode in modes:
            d=old/name
            if h=='B' and mode=='nominal' and name=='show':continue
            for i in range(6):
                gate()
                tag=f'{name}-{mode}-{i:02d}'
                rows.append(gait(d/f'{mode}-{i:02d}',i==0 or get(d/f'{mode}-{i:02d}'/'metrics.json')['fall'],tag))
    if h=='A':
        for i in range(6):rows.append(gait(old/'show'/f'nominal-{i:02d}',i==0,f'show-nominal-{i:02d}'))
        dump(rep/'historical_waterfall.json',waterfall(get(base/'jobs/A/final/summary.json')+get(base/'jobs/B/final/summary.json')))
    else:
        tab=np.genfromtxt(old/'pre/transfer.csv',delimiter=',',names=True)
        for i in [0,1]:
            z=tab[(tab['axis']==i)&(tab['k']==50)]
            assert len(z)==18
            side='RL'[i]
            assert np.allclose(z[z['sign']==1]['motor_'+side]-z[z['sign']==-1]['motor_'+side],1.)
            print('paired projected torque difference',side,np.mean(z[z['sign']==1][side+'_projected']-z[z['sign']==-1][side+'_projected']))
    gate(60,True)
    model=base/'jobs/models'
    sim.batch('dev',range(6),modes,R/'eval/input090',model/'human.npz',sim.devices(model),speed=.90)
    for mode in modes:
        for i in range(6):rows.append(gait(R/'eval/input090'/f'{mode}-{i:02d}',i==0,f'input090-{mode}-{i:02d}'))
    dump(rep/'diagnostics.json',rows)
    print(len(rows),'paired dev checks')
    for mode in modes:
        for key in ['show','input090']:
            group=[e for e in rows if e['mode']==mode and e['tag'].startswith(key)]
            if group:print(key,mode,sum(not e['fall'] for e in group),round(np.mean([e['dy'] for e in group]),2))
    for i in range(30):
        dirs=[old/'final'/f'{m}-{i:02d}' for m in sim.MODES[:4]]
        if not dirs[0].exists() or not any(get(d/'metrics.json')['fall'] and get(d/'metrics.json')['seconds']<5 for d in dirs):continue
        fig,ax=plt.subplots(3,1,figsize=(8,6),layout='constrained',sharex=True)
        for d in dirs:
            with np.load(d/'trace.npz') as a:
                t=a['time'][:251];p=a['pose'][:len(t)]
                ax[0].plot(t,p[:,2],label=d.name)
                ax[1].plot(t,p[:,1]-p[0,1]);ax[2].plot(t,np.degrees(np.unwrap(p[:,3])-p[0,3]))
        for sub,label in zip(ax,['Pelvis height (m)','World Y (m)','Yaw change (deg)']):sub.set_ylabel(label)
        ax[0].legend(ncol=2);ax[2].set_xlabel('Time from start (s)')
        fig.savefig(rep/f'early-{i:02d}.png');plt.close(fig)
if __name__=='__main__':main()

