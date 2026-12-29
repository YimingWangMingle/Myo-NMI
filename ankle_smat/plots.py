"""White-background vector and raster diagnostics from stored loads and positions."""
from film import median_index
from trials import *
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
C1='#BC4621';C2='#13668A';BLACK='#122D42';G='#067565'
mpl.rcParams.update({'figure.facecolor':'white','axes.facecolor':'white','axes.spines.top':False,
  'axes.spines.right':False,'axes.labelcolor':BLACK,'text.color':BLACK,'legend.frameon':False,
  'axes.titleweight':'bold','axes.grid':True,'grid.alpha':.16,'axes.axisbelow':True,'svg.fonttype':'none',
  'font.family':'DejaVu Sans','axes.titlesize':13,'font.size':11})
def save(f,n,sources,idx,span):
    files={}
    for ext in ('png','svg'):
        p=A0/'figures'/(n+'.'+ext);f.savefig(p,dpi=180,bbox_inches='tight',facecolor='white');files[p.name]=sha(p)
    plt.close(f)
    put(A0/'manifest'/(n+'.figure.json'),dict(outputs=files,sources={str(p.relative_to(A0)):sha(p) for p in sources},
      index=idx,seed='H1 frozen / no randomization',seconds=span,version=P['version'],script=sha(__file__),
      checkpoint=sha(A0/'checkpoints/human.npz'),decode='static SVG and PNG'))
def rows(f):return list(csv.DictReader(f.open()))
def bench():
    p=A0/'evaluation/sweep.csv'
    cells=rows(p)
    f,axes=plt.subplots(1,2,figsize=(13,5.6),layout='constrained')
    f.suptitle('A0    /    Steady tension at fixed ankle angle',fontsize=18,weight='bold')
    for s,ax in zip(SIDES,axes):
        data=np.array([float(r['actual_N']) for r in cells if r['order']=='up' and r['side']==s]).reshape(7,6)
        im=ax.imshow(data,vmin=0,vmax=100,cmap='viridis',aspect='auto')
        for (i,j),v in np.ndenumerate(data):
            ax.text(j,i,f'{v:.1f}',ha='center',va='center',color='white' if v<58 else BLACK,weight='bold')
        ax.set_xticks(range(6),C['targets_N']);ax.set_yticks(range(7),['-20','-10','0','10','14.6','15','19.996'])
        ax.grid(False);ax.set(xlabel='Requested force (N)',ylabel='Ankle dorsiflexion (deg)',title='Right' if s=='R' else 'Left')
    f.colorbar(im,ax=axes,label='Measured tension (N)',shrink=.8)
    save(f,'01_tension',[p],None,'1 s holds')
    p=A0/'trajectories/release.npz';q=A0/'evaluation/release.csv'
    with np.load(p) as z:series=z['path']
    f,axes=plt.subplots(2,2,figsize=(13,7.4),layout='constrained',sharex=True)
    f.suptitle('A0    /    Payout stops at the installed length',fontsize=18,weight='bold')
    for j,amp in enumerate((40,100)):
        for deg,col in zip((-20,0,10,14.6),(G,C2,'#8859A5',C1)):
            t=next(a for a in rows(q) if a['side']=='R' and float(a['nominal_deg'])==deg and int(a['request_N'])==amp)
            track=series[int(t['trace_id'])];x=np.arange(len(track))*DT-2
            for k in range(2):axes[k,j].plot(x,track[:,1+k],label=f'{deg:g} deg',color=col,lw=2)
        for k in range(2):
            axes[k,j].set_xlim(-.16,.16);axes[k,j].axvline(0,color=BLACK,lw=1,ls='--')
        axes[0,j].set_title(f'{amp} N to zero     /    R and L coincide')
        axes[1,j].set_xlabel('Time since release command (s)')
    axes[0,0].set_ylabel('Measured force (N)');axes[1,0].set_ylabel('Stroke (mm)')
    axes[1,1].legend(loc='upper right',fontsize=9)
    save(f,'02_release',[p,q],None,[-.16,.16])
    phase=A0/'evaluation/phase_loss.csv'
    f,ax=plt.subplots(figsize=(12,4),layout='constrained')
    for side,col,shift in [('R',C1,-1),('L',C2,1)]:
        d=[r for r in rows(phase) if r['side']==side]
        ax.bar(np.arange(2.5,100,5)+shift,[100*float(t['lost_frac']) for t in d],2,label=side,color=col)
    ax.axvspan(30,55,color=G,alpha=.12,label='Target interval')
    ax.set(xlim=(0,100),ylim=(0,105),xticks=np.arange(0,101,5),xlabel='Stride phase (%)',
           ylabel='Samples with <1 N range (%)',title='Same ankle path    /    loss of authority across the stride')
    ax.legend(loc='upper left')
    i=read(A0/'evaluation/moving.json')['index']
    save(f,'03_authority',[phase,paths('passive',i)[1]],i,[10,90])
def time_plots():
    idx=median_index()
    for mode in ['phase','pulse','constant','passive']:
        p,zp=paths(mode,idx);a=read(p)['summary'];assert a['nsub']==108000
        with np.load(zp) as z:
            load=z['physics'].reshape(4500,24,2,len(COLS))
            q=load[:,-1,:,1];F=load[:,-1,:,7];tau=load[:,-1,:,3]
            t=z['time'][1:]
            diff=load[:,:,:,1]-load[:,:,:,0]
            power=[(diff*load[:,:,:,k]).sum(axis=1)*HZ for k in [2,3]]
            line=(load[:,:,:,11]*load[:,:,:,7]).mean(axis=1)/1000
            cmd=z['command_N'][:-1];on=z['on'][1:];v=z['vgrf_N'][1:]
        f,axes=plt.subplots(6,2,figsize=(14,11),layout='constrained',sharex=True,sharey='row')
        f.suptitle(f'A0    /    {mode.capitalize()}    /    dev {idx:02}    /    controller and biomechanics',fontsize=18,weight='bold')
        for j,s in enumerate(SIDES):
            for k,values in enumerate([(cmd,F),(np.degrees(q),),(tau,),(line,power[1]),(power[0],),(v,)]):
                ax=axes[k,j]
                ax.fill_between(t,0,1,where=on[:,j],transform=ax.get_xaxis_transform(),color=G,alpha=.08)
                for l,a1 in enumerate(values):
                    name=[['command','actual'],['angle'],['applied'],['line','at joint'],['muscle'],['vertical']][k][l]
                    ax.plot(t,a1[:,j],lw=1.35,color=[C2,C1][l],label=name,ls='--' if k==0 and l==0 else '-')
                if len(values)>1:ax.legend(fontsize=8,loc='upper right',ncol=2)
                ax.set_xlim(12,16)
            axes[0,j].set_title(('Right' if s=='R' else 'Left')+'   /   shading = support')
            axes[-1,j].set_xlabel('Time (s)')
        for ax,label in zip(axes[:,0],['Force (N)','Ankle (deg)','Torque (Nm)','Device (W)','Muscle (W)','GRF (N)']):ax.set_ylabel(label)
        save(f,'04_'+mode,[zp],idx,[12,16])
    f,ax=plt.subplots(figsize=(12,4.5),layout='constrained');sources=[]
    for name in ['bare','mass','passive','constant','pulse','phase']:
        p,zp=paths(name,idx)
        with np.load(zp) as z:
            xy=z['points'][:,0,:2];xy=xy-xy[0]
            ax.plot(*xy.T,label=name,lw=1.7)
        sources.append(zp)
    ax.axhspan(-1,1,color=G,alpha=.1,label='End-point criterion')
    ax.legend(ncol=2,loc='upper left',fontsize=9)
    ax.set(xlabel='Forward displacement (m)',ylabel='Lateral displacement (m)',title=f'Dev {idx:02}    /    world-frame paths    /    lateral scale expanded')
    save(f,'05_paths',sources,idx,[0,90])
if __name__=='__main__':bench();time_plots()
