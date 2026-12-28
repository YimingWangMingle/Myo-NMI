"""Camera-ready aggregate graphics and a measured transfer example."""
from h2stats import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,Patch
from matplotlib.lines import Line2D
from matplotlib.colors import TwoSlopeNorm,LinearSegmentedColormap

INK='#132E42'
GRAY='#516779'
LIGHT='#D9E5EB'
TEAL='#00867D'
BLUE='#2363AA'
ORANGE='#C5651C'
RED='#AD413B'
VIOLET='#714EAA'
COL=[INK,TEAL,BLUE,VIOLET,ORANGE,RED]
K={P:GRAY,F:ORANGE,Y:TEAL,M:BLUE,L:VIOLET,T:BLUE,E:TEAL,D:RED}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.edgecolor':LIGHT,'axes.spines.top':False,
    'axes.spines.right':False,'text.color':INK,'axes.labelcolor':GRAY,'xtick.color':GRAY,'ytick.color':INK,
    'axes.titlecolor':INK,'axes.titlelocation':'left','axes.titleweight':'bold','axes.titlepad':12,'axes.titlesize':13,
    'xtick.major.size':0,'ytick.major.size':0,'pdf.fonttype':42,'axes.unicode_minus':True,'legend.frameon':False})
def start(n,title,sub,h=8):
    fig=plt.figure(figsize=(14,h),facecolor='white')
    fig.text(.053,.948,'H2     /     '+n+'                                         FROZEN HUMAN     •     SIMULATION',
             color=TEAL,weight='bold',size=10)
    fig.text(.05,.884,title,size=22,weight='bold')
    fig.text(.052,.837,sub,size=12,color=GRAY)
    return fig
def finish(fig,name,text):
    fig.text(.051,.032,text,color=GRAY,size=10.5)
    folder=O/'figures'
    folder.mkdir(exist_ok=True)
    for ext in ('png','pdf'):
        fig.savefig(folder/(name+'.'+ext),dpi=300,facecolor='white',metadata={'Creator':'Myo-NMI H2'})
    plt.close(fig)
def guides(ax):
    ax.grid(axis='x',color=LIGHT,lw=.8)
    ax.set_axisbelow(True)
    ax.axvline(0,color=INK,lw=1,zorder=1)
def stages(ax):
    ax.axvspan(20,50,color='#EDF6F6',lw=0,zorder=-3)
    ax.axvspan(50,60,color='#FCEEDC',lw=0,zorder=-3)
    ax.set_xlim(0,90)
    ax.set_xticks([0,20,35,50,60,75,90])
    ax.grid(axis='y',color=LIGHT,lw=.7)
    ax.set_axisbelow(True)
def show(v,fmt='.2f'):
    return '—' if v is None else format(v,fmt)
def dot(ax,v,y,color):
    if v['J_pct'] is None:return
    if v['enough']:
        ax.plot([v['J_lo'],v['J_hi']],[y,y],lw=2,color=color,solid_capstyle='round')
    ax.scatter([v['J_pct']],[y],s=48,color=color if v['enough'] else 'white',edgecolors=color,lw=1.7,zorder=4)

def e1(s):
    fig=start('01   /   E1','Scripted capacity and walking stability',
      'Passive device   •   24 paired development starts per row   •   L / R minima shown at left',9)
    grid=fig.add_gridspec(6,3,width_ratios=[1.25,1.35,1],left=.16,right=.947,bottom=.13,top=.74,hspace=.31,wspace=.19)
    curves=schedules()
    for i,c in enumerate(CAP):
        ax,bx,cx=[fig.add_subplot(grid[i,j]) for j in range(3)]
        if i==0:
            ax.set_title('Active capacity (%)')
            bx.set_title('Still walking (n / 24)')
            cx.set_title('Strict passes (n / 24)')
        for u in [ax,bx]:
            stages(u)
            if i<5:u.tick_params(labelbottom=False)
            else:u.set_xlabel('Time (s)')
        for side,color,ls in [(0,BLUE,'-'),(1,ORANGE,'--')]:
            ax.plot(np.arange(4500)/50,curves[c][:,side]*100,color=color,lw=2,ls=ls)
        ax.set_ylim(78,102)
        ax.set_yticks([80,100])
        ax.text(-.40,.61,c,weight='bold',color=COL[i],transform=ax.transAxes,size=12)
        ax.text(-.40,.25,' / '.join(f'{100*q:g}' for q in LOW[c])+'%',size=10,color=GRAY,transform=ax.transAxes)
        ts=sorted(v['seconds'] for v in s.wide(c,P) if v['fall'])
        xx=[0]+ts+[90]
        yy=[24]+[23-j for j in range(len(ts))]+[24-len(ts)]
        bx.step(xx,yy,where='post',lw=2,color=COL[i])
        bx.fill_between(xx,yy,step='post',color=COL[i],alpha=.08)
        bx.set_ylim(-1,26);bx.set_yticks([0,12,24])
        bx.text(1.02,.46,str(24-len(ts)),transform=bx.transAxes,color=COL[i],weight='bold')
        r=s.cond[c,P]
        cx.set_xlim(0,29);cx.set_ylim(-.6,.6);cx.axis('off')
        cx.barh(0,24,height=.46,color='#EAF0F3')
        cx.barh(0,r['passed'],height=.46,color=COL[i])
        cx.text(25,0,f"{r['passed']}/24",va='center',weight='bold')
    fig.legend(handles=[Line2D([],[],color=BLUE,label='Left'),Line2D([],[],color=ORANGE,ls='--',label='Right'),
                         Patch(color='#EDF6F6',label='Decline'),Patch(color='#FCEEDC',label='Minimum')],
               loc='upper right',bbox_to_anchor=(.96,.976),ncol=4)
    finish(fig,'01_capacity','Falls before 20 s precede the reduction. Survival includes all starts. A 90 s completion may fail strict criteria.')

def e2(s):
    fig=start('02   /   E2','Does assistance reduce activation cost per metre?',
       'Positive favours assistance. Points show mean paired reductions. Bars show 95% bootstrap intervals when n ≥ 10.',8.6)
    grid=fig.add_gridspec(2,2,left=.15,right=.87,bottom=.13,top=.74,hspace=.52,wspace=.62)
    tags=[P+'-'+P,F+'-'+P,Y+'-'+P,M+'-'+P,Y+'-'+F]
    vals=[s.results[tag,c,''] for c in CAP[:4] for tag in tags]
    amp=max([abs(v[k]) for v in vals for k in ('J_pct','J_lo','J_hi') if v[k] is not None]+[.05])*1.15
    for j,c in enumerate(CAP[:4]):
        ax=fig.add_subplot(grid[j//2,j%2])
        ax.set_title(c+('   /   primary: Phase vs Passive' if j==1 else ''))
        guides(ax);ax.set_xlim(-amp,amp);ax.set_ylim(-.55,4.55)
        ax.set_yticks(range(5),['Phase vs Fixed','Nominal PPO','Phase','Fixed','Passive (ref.)'])
        for a,t in enumerate(tags):
            v=s.results[t,c,'']
            y=4-a
            dot(ax,v,y,K[v['test']])
            ax.text(1.035,y,show(v['J_pct'],'+.2f')+'%   ·   '+str(v['n']),transform=ax.get_yaxis_transform(),
                    size=10,va='center',color=INK if v['enough'] else GRAY)
        ax.axhline(.5,color=LIGHT)
        if j>=2:ax.set_xlabel('Reduction in J (%)')
    finish(fig,'02_assistance','Reference is Passive except in the final row. Right labels give mean and n. Open symbols indicate fewer than 10 paired sources.')

def heat(s):
    fig=start('03   /   E3','Capacity × assistance library',
        'Relative to Passive   •   mean reduction in J (%) ↑    /    valid pairs    /    strict passes out of 24',8.5)
    ax=fig.add_axes([.14,.20,.82,.54])
    axes=[P]+ACT
    vals=[s.results[a+'-'+P,c,''] for c in CAP[:4] for a in axes]
    lim=max([abs(v['J_pct']) for v in vals if v['enough']]+[.05])
    cmap=LinearSegmentedColormap.from_list('burden',['#9D382A','#F2B48A','#F1F6F8','#90D4CA','#00685D'])
    norm=TwoSlopeNorm(0,-lim,lim)
    ax.set(xlim=(0,6),ylim=(4,0))
    ax.set_xticks(np.arange(6)+.5,['Passive','Phase','Left boost','Right boost','Lead','Lag'])
    ax.xaxis.tick_top()
    ax.set_yticks(np.arange(4)+.5,CAP[:4])
    ax.tick_params(labelsize=13,pad=9)
    for spine in ax.spines.values():spine.set_visible(False)
    for i,c in enumerate(CAP[:4]):
        for j,a in enumerate(axes):
            v=s.results[a+'-'+P,c,'']
            q=v['J_pct']
            col=cmap(norm(q)) if v['enough'] else '#E2E6E9'
            fg='white' if v['enough'] and abs(q)>.74*lim else INK
            ax.add_patch(Rectangle((j+.007,i+.012),.986,.976,facecolor=col,edgecolor='white'))
            ax.text(j+.5,i+.40,show(q,'+.2f')+('%' if q is not None else ''),ha='center',va='center',weight='bold',color=fg,size=16)
            ax.text(j+.5,i+.68,f"n {v['n']}   ·   {v['passed_test']}/24",ha='center',va='center',size=11,color=fg)
    cb=fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cmap),cax=fig.add_axes([.31,.11,.47,.021]),orientation='horizontal')
    cb.outline.set_visible(False)
    fig.text(.20,.11,'Higher cost',color=RED,weight='bold')
    fig.text(.81,.11,'Lower cost',color=TEAL,weight='bold')
    finish(fig,'03_library','Grey cells have fewer than 10 pairs. This development matrix was excluded from selection. No active candidate cleared calibration.')

def transfer(s):
    fig=start('04   /   E1','Where does activation cost change?',
      'Passive vs same-source Normal Passive   •   positive values indicate more cost   •   the two components sum to the total',8)
    axes=[fig.add_axes([.16,.17,.34,.54]),fig.add_axes([.60,.17,.32,.54])]
    for ax,k,title in zip(axes,['','w50_60_'],['Full trial   /   0–90 s','Minimum capacity   /   50–60 s']):
        guides(ax);ax.set_title(title)
        for i,c in enumerate(CAP[1:]):
            v=s.results['capacity-Normal',c,k]
            y=4-i
            for off,m,col in zip([.21,0,-.21],['J','J4','J22'],[INK,TEAL,ORANGE]):
                if v[m+'_delta'] is not None:ax.barh(y+off,v[m+'_delta'],height=.17,color=col)
            ax.text(1.03,y,f"n {v['n']}",transform=ax.get_yaxis_transform(),va='center',size=10)
        ax.set_yticks(np.arange(5),CAP[1:][::-1] if not k else ['']*5)
        ax.set_ylim(-.55,4.55);ax.set_xlabel('Change in J (s/m)')
    fig.legend(handles=[Patch(facecolor=color,label=lab) for lab,color in zip(['All 26','Target 4','Other 22'],[INK,TEAL,ORANGE])],
               loc='upper right',bbox_to_anchor=(.95,.98),ncol=3)
    finish(fig,'04_muscles','Only paired strict passes with a window speed difference ≤ 0.03 m/s. Missing bars with n = 0 indicate no eligible pairs.')

def tracefile(r):
    f=R/('runs' if r['host']==H else 'foreign')/r['id']/'trace.npz'
    assert sha(f)==r['trace_sha']
    return f
def force(s):
    plan=get(O/'selection.json')['assist']
    data=get(O/'selected.json')
    r,b=[data[plan['ids'][k]] for k in (2,0)]
    with np.load(tracefile(r)) as z,np.load(tracefile(b)) as f:
        t={k:z[k] for k in z.files}
        ref={k:f[k] for k in ('time','hip','interval')}
    pole=0
    toe=t['feet'][:,pole]
    times=t['time'][1:]
    hits=times[np.flatnonzero(np.diff(toe.astype(int))==1)+1]
    fig=start('05   /   E2','From motor request to hip transfer',
        'Mild   •   Phase and Passive   •   same start   •   right side   •   one recorded example per controller',10)
    grid=fig.add_gridspec(5,2,left=.115,right=.96,bottom=.125,top=.75,width_ratios=[1.55,1],hspace=.16,wspace=.18)
    end=min(times[-1],ref['time'][-1])
    start_s=max(0,min(52,end-3))
    for j in range(2):
        for i in range(5):
            ax=fig.add_subplot(grid[i,j])
            if not i:ax.set_title('Capacity decline and recovery' if j==0 else f'Step detail   /   {start_s:.1f}–{min(end,start_s+3):.1f} s')
            if not j:stages(ax)
            else:
                ax.set_xlim(start_s,min(end,start_s+3))
                for x in hits:
                    if start_s<=x<=start_s+3:ax.axvline(x,color='#8D9CB4',lw=1.2,ls=':')
            ax.axhline(0,color=LIGHT,zorder=-1)
            if i==0:
                ax.plot(times,4*t['raw'][:,pole],color=VIOLET,lw=1.8)
                ax.plot(times,t['cmd'][:,pole],color=TEAL,lw=1.1,ls='--')
            elif i==1:
                ax.plot(times,t['motor'][:,pole],color=TEAL,lw=1.1)
            elif i==2:
                ax.plot(ref['time'][1:],ref['hip'][:,pole],color=ORANGE,lw=1.)
                ax.plot(times,t['hip'][:,pole],color=TEAL,lw=1.1)
            elif i==3:
                ax.plot(times,t['power'][:,pole],color=TEAL,lw=1.1)
            else:
                ax.plot(ref['time'][1:],ref['interval'][:,1],color=ORANGE,lw=1)
                ax.plot(times,t['interval'][:,1],color=TEAL,lw=1.1)
                ax.axhline(50,color=RED,ls='--',lw=1)
            if not j:ax.set_ylabel(['Request / cmd\n(N·m)','Motor\n(N·m)','Hip transfer\n(N·m)','Motor power\n(W)','Strap gap\n(mm)'][i])
            if i<4:ax.tick_params(labelbottom=False)
            else:ax.set_xlabel('Simulation time (s)')
    fig.legend(handles=[Line2D([],[],label=lab,color=color,ls=ls,lw=2) for lab,color,ls in
                 [('Raw request',VIOLET,'-'),('Shield command',TEAL,'--'),('Phase',TEAL,'-'),('Passive',ORANGE,'-'),('Right contact',GRAY,':')]],
               loc='upper right',bbox_to_anchor=(.96,.817),ncol=5)
    finish(fig,'05_transmission','Cuff torque includes passive interaction. Motor power is averaged over physical steps. Tinted bands show decline and minimum capacity.')

def choice(s):
    if not s.uni and all(v is None for v in s.look.values()):
        return screening(s)
    fig=start('06   /   E3','Does capacity information change the outcome?',
          'Each row compares two locked rules on identical physical capacity. Positive values favour the informed lookup.',7.8)
    for j,tag in enumerate(['lookup-uniform','lookup-swapped']):
        ax=fig.add_axes([.15+j*.43,.22,.28,.5])
        guides(ax)
        ax.set_title(['Lookup vs uniform','Lookup vs swapped cue'][j])
        for i,c in enumerate(CAP[:4]):
            v=s.results.get((tag,c,''))
            if v is not None:
                dot(ax,v,3-i,TEAL if not v['identical'] else GRAY)
                label=f"n {v['n']}" if not v['identical'] else f"same · {v['n']}"
            else:label='N/A'
            ax.text(1.04,3-i,label,transform=ax.get_yaxis_transform(),va='center',size=10)
        ax.set_yticks(range(4),CAP[:4][::-1] if not j else ['']*4)
        ax.set_ylim(-.5,3.5);ax.set_xlabel('Reduction in J (%)')
        if max(abs(v) for v in ax.get_xlim())<.06:ax.set_xlim(-.1,.1)
    fig.text(.15,.104,'Uniform   '+str(s.uni)+'      /      Lookup   '+'    •    '.join(f'{c}  {a}' for c,a in s.look.items()),weight='bold',size=11)
    finish(fig,'06_lookup','Same = identical selected branch. Counts give valid pairs. 95% intervals require n ≥ 10. No learned context policy was tested.')

def plots(s):
    for f in (e1,e2,heat,transfer,force,choice,activation):f(s)


def activation(s):
    fig=start('07   /   E1','Activation during each second of walking',
        'Descriptive within-condition means   •   Passive   •   24 initial sources per row   •   gray line gives the available count',10)
    grid=fig.add_gridspec(6,4,left=.135,right=.972,bottom=.112,top=.76,wspace=.25,hspace=.34,
                          width_ratios=[1.,1.,1.,.68])
    rows=[]
    stats={}
    for c in CAP:
        x=np.full((24,90,3),np.nan)
        for i,v in enumerate(s.wide(c,P)):
            with np.load(tracefile(v)) as z:
                n=v['steps']//1200
                x[i,:n]=z['I'][:n*50].reshape(n,50,3).sum(axis=1)
        count=np.isfinite(x[:,:,0]).sum(axis=0)
        assert np.all(count>0)
        avg=np.nanmean(x,axis=0)
        np.testing.assert_allclose(avg[:,0],avg[:,1]+avg[:,2])
        stats[c]=(avg,count)
        rows.extend(dict(cap=c,second_start=j,n=count[j],all26=a[0],target4=a[1],other22=a[2]) for j,a in enumerate(avg))
    table(O/'activation_by_second.csv',rows)
    for i,c in enumerate(CAP):
        avg,count=stats[c]
        for j,(label,color) in enumerate(zip(['All 26','Target 4','Other 22','Contributors (n)'],[INK,TEAL,ORANGE,GRAY])):
            ax=fig.add_subplot(grid[i,j])
            stages(ax)
            if i==0:ax.set_title(label)
            if i<5:ax.tick_params(labelbottom=False)
            else:ax.set_xlabel('Time (s)')
            if j==0:ax.set_ylabel(c,color=COL[i],weight='bold',labelpad=12)
            if j<3:
                all_x=np.concatenate([v[0][:,j] for v in stats.values()])
                a,b=all_x.min(),all_x.max()
                ax.set_ylim(a-(b-a)*.08,b+(b-a)*.08)
                ax.plot(np.arange(90)+.5,avg[:,j],lw=1.35,color=color)
            else:
                ax.set_xticks([0,20,50,90])
                ax.set_ylim(-1,26);ax.set_yticks([0,12,24])
                ax.step(np.arange(91),np.r_[count,count[-1]],where='post',color=GRAY,lw=1.7)
    finish(fig,'07_activation','Sum of squared activations, averaged over complete 1 s bins (unitless). Changing samples preclude paired inference from these curves.')

def screening(s):
    fig=start('06   /   E3','Why no curve qualified for the lookup',
              'All five candidates exceeded the 50 mm strap limit on the same two calibration starts in each capacity condition.',8)
    assert len(s.screen)==2 and all(q['same_2s'] and q['n']==20 and q['all_full_gap'] for q in s.screen)
    for j,q in enumerate(s.screen):
        ax=fig.add_axes([.105+j*.465,.23,.385,.45])
        ax.axhspan(50,60,facecolor='#FCEBE5')
        ax.axhline(50,color=RED,ls='--',lw=1)
        for key,color,lab in [('passive',ORANGE,'Passive calibration'),('active',TEAL,'All active curves')]:
            v=q[key]
            x=np.arange(len(v['profile_mm']))/50
            ax.plot(x,v['profile_mm'],color=color,label=lab,lw=2 if key=='passive' else 1.5,ls='--' if key=='passive' else '-')
            ax.scatter(v['peak_s'],v['peak_mm'],color=color,s=24,zorder=4)
        a=q['active']
        ax.set_title(f"Calibration start {j+1}    /    peak {a['peak_mm']:.2f} mm")
        ax.set(xlim=(0,2),ylim=(0,60),xlabel='Time from reset (s)')
        ax.set_yticks([0,10,20,30,40,50,60])
        if j==0:ax.set_ylabel('Peak strap gap per interval (mm)')
        ax.text(.02,.06,f"First exceedance at {a['first_s']:.2f}–{a['first_s']+.02:.2f} s",
                transform=ax.transAxes,weight='bold',color=RED,bbox=dict(facecolor='white',alpha=.92,edgecolor='none'))
    ax.legend(loc='upper center',bbox_to_anchor=(-.2,-.22),ncol=2)
    finish(fig,'06_lookup','Each active line represents 20 identical prefixes per start. Both Passive records also exceed 50 mm before the scripted decline at 20 s.')
