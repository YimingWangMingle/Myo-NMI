"""Meeting charts from verified CSV and linked, real sampled trajectories."""
from analyze import *
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt, font_manager, colors
from matplotlib.patches import FancyBboxPatch
import csv
for f in ['/System/Library/Fonts/Hiragino Sans GB.ttc','/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc']:
    if Path(f).exists():
        font_manager.fontManager.addfont(f)
        font=font_manager.FontProperties(fname=f).get_name();break
else:font='DejaVu Sans'
navy='#112D44';gray='#4C697C';teal='#007565';old='#965136';red='#BA462A';blue='#236297';pale='#E8F4F1'
colorset={'11':old,'14':teal}
plt.rcParams.update({'font.family':[font,'DejaVu Sans'],'font.size':11,'axes.unicode_minus':False,'text.color':navy,'axes.labelcolor':gray,'xtick.color':gray,'ytick.color':gray,
'axes.titleweight':'bold','axes.titlepad':12,'axes.titlesize':14,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#BCCED9','axes.grid':True,
'axes.axisbelow':True,'grid.color':'#E2EBF1','grid.linewidth':.7,'axes.facecolor':'white','savefig.facecolor':'white','legend.frameon':False,'pdf.fonttype':3})
D=ROOT/'figures';D.mkdir(exist_ok=True)
def csvrows(n):
    with open(E/(n+'.csv')) as f:return list(csv.DictReader(f))
def chart(no,title,subtitle,r=1,c=1,w=13,h=7):
    fig,axes=plt.subplots(r,c,figsize=(w,h),squeeze=False)
    fig.text(.055,.956,'MYO-NMI     /     A0-R      +      '+no,fontsize=11,color=teal,weight='bold')
    fig.text(.055,.883,title,fontsize=21,color=navy,weight='bold')
    fig.text(.055,.828,subtitle,fontsize=11,color=gray)
    fig.subplots_adjust(left=.086,bottom=.155,right=.965,top=.72,wspace=.25,hspace=.55)
    return fig,axes
def save(f,name,note):
    f.text(.055,.045,note,color=gray,fontsize=10)
    for suf in ['png','pdf']:f.savefig(D/(name+'.'+suf),dpi=180)
    plt.close(f)
def chain():
    f,ax=chart('01   /   R1','一次 0.833 毫秒的积分，实际传力分两次计算','v1.4 先预测受力并推进人体，随后根据步末的实际位移确认形变和能量。每个物理步只提交一次状态。',h=6.7)
    a=ax[0,0];a.set_axis_off();a.set_xlim(0,1);a.set_ylim(0,1)
    boxes=[('01   上层指令','双侧各 0 至 100 N','每 20 ms 更新'),('02   物理行程','收 300，放 500 mm/s','最大行程为原长的 30%'),('03   黏弹界面','单向受拉，允许松弛','预测本步平均交互力'),('04   人体受力','鞋跟与小腿反向受力','投影得到踝关节力矩'),('05   推进人体','26 路肌肉共同作用','MuJoCo 积分一次'),('06   提交状态','按实际端距更新形变','核对储能、耗散和机械功')]
    for i,(t,b,c) in enumerate(boxes):
        x=(i if i<3 else 5-i)*.343+.007;y=.625 if i<3 else .075
        a.add_patch(FancyBboxPatch((x,y),.282,.305,boxstyle='round,pad=.012,rounding_size=.02',facecolor=pale if i in (2,5) else '#EFF4F8',edgecolor='none'))
        a.text(x+.012,y+.226,t,color=teal if i in (2,5) else blue,size=15,weight='bold')
        a.text(x+.012,y+.131,b,size=12);a.text(x+.012,y+.047,c,size=11,color=gray)
        if i!=5:
            p1,p2=(((x+.295,y+.15),(x+.328,y+.15)) if i<2 else ((x+.14,y-.02),(x+.14,y-.213)) if i==2 else ((x-.015,y+.15),(x-.05,y+.15)))
            a.annotate('',p2,p1,arrowprops=dict(arrowstyle='-|>',lw=1.8,color=teal))
    save(f,'01_force_chain','主动分量由同轨迹完全释放参考得到，最多 100 N。只对人体施加一次总交互力。断电响应和硬件安全上限未知。')
def statics():
    rows=csvrows('static')
    def get(v,s='R',n='0'):
        return sorted([r for r in rows if r['side']==s and r['version']==v and r['step']==n],key=lambda r:float(r['angle_deg']))
    f,ax=chart('02   /   R3','零指令下，背屈仍能拉紧绑带','双侧固定姿态。点为最后 200 ms 的平均值，连线只用于读图。站姿安装点与踝角 0° 分开测量。',1,2)
    for j,s in enumerate(SIDE):
        a=ax[0,j]
        for v in ('11','14'):
            g=get(v,s)
            a.plot([float(r['angle_deg']) for r in g],[float(r['F_N']) for r in g],color=colorset[v],marker='o' if v=='11' else 's',lw=2.4,ms=6,label='v1.'+v[1])
        a.set(title=('右踝','左踝')[j],xlabel='实际踝角（度，背屈为正）',ylabel='交互力（N）',ylim=(-6,112),xticks=[-20,-10,0,10,15,20])
        a.legend(loc='upper left');a.annotate('47.15 N',(19.996,47.15),(9.5,48),color=teal)
    save(f,'02_passive','安装站姿为 -0.819°。v1.4 的安装原长多 10 mm。名义 20° 受模型关节上限约束，实际为 19.996°。')
    f,ax=chart('03   /   R3','相同指令下，主动分量与交互力的上限不同','固定右踝，左侧结果相同。升序六档，每个格子为稳态均值，单位 N。左侧两图是旧版，右侧两图是新版。',1,4,w=15,h=7)
    f.subplots_adjust(left=.065,wspace=.14,right=.985,bottom=.15)
    cm=colors.LinearSegmentedColormap.from_list('load',['#F1F6FA','#87CABF','#057C74','#133954'])
    for j,(v,key) in enumerate(itertools.product(('11','14'),('active_N','F_N'))):
        a=ax[0,j];a.grid(False)
        z=np.array([[float(r[key]) for r in get(v,n=str(i))] for i in range(6)]).T
        a.imshow(z,vmin=0,vmax=150,cmap=cm,aspect='auto')
        a.set(xticks=np.arange(6),xticklabels=range(0,101,20),yticks=np.arange(8),yticklabels=(['-20°','-10°','安装','0°','10°','14.6°','15°','20°'] if not j else ['']*8),xlabel='单侧指令（N）',title='v1.'+v[1]+'  '+('主动分量' if j%2==0 else '总交互力'))
        for (y,x),t in np.ndenumerate(z):a.text(x,y,f'{t:.1f}',color='white' if t>=79 else navy,ha='center',va='center',fontsize=9)
    save(f,'03_command','v1.4 在 -20° 时首先受限于行程。背屈到允许上限时，被动分量约 47.15 N，交互力可达 147.15 N。')
    f,ax=chart('04   /   R3','撤令后，界面回到当前姿态的被动基线','安装站姿，右侧。0 秒发出指令，1 秒撤令。虚线为指令，曲线取每一个物理时间步的交互力。',1,2)
    for j,amp in enumerate((40,100)):
        a=ax[0,j]
        for v in ('11','14'):
            r,p,_=receipts('static')[f'static-{v}-00'];sel=[x for x in r['segments'] if x['trial']==f'p{amp}']
            with np.load(p) as z:vals=z['data'][sel[0]['start']:sel[-1]['end'],0]
            tx=(np.arange(len(vals))+1)/1200-1
            if v=='11':a.plot(tx,vals[:,1],ls='--',color=gray,lw=1.4,label='请求')
            a.plot(tx,vals[:,2],lw=2.2,color=colorset[v],label='v1.'+v[-1])
        a.set(title=f'0 → {amp} → 0 N',xlim=(-.05,1.3),ylim=(-3,amp*1.13),xlabel='时间（秒）',ylabel='交互力（N）')
        a.legend(loc='lower center',ncol=3)
    save(f,'04_steps','稳定判定要求末 0.2 秒力与形变等变量的极差均不超过 0.001。阶跃响应、行程与全姿态回落延迟见 step.csv。')
def dynamic():
    rows=csvrows('phase_bins')
    f,ax=chart('05   /   R4','同一踝部运动下的步相脉冲响应','离线重放 A0 被动轨迹，左右各 74 个完整周期。每 5% 周期一个区间。浅色区域为请求 40 N 的 30% 至 55% 窗口。',2,2,w=14,h=9.2)
    f.subplots_adjust(hspace=.4,wspace=.19,top=.75,bottom=.12)
    for j,s in enumerate(SIDE):
        for k,key in enumerate(('total_N','torque_Nm')):
            a=ax[k,j];a.axvspan(30,55,color=pale)
            for v in ['11','14']:
                z=[r for r in rows if r['side']==s and r['version']==v and r['path']=='A0' and r['profile']=='phase']
                t=np.arange(2.5,100,5)
                a.plot(t,[float(r[key]) for r in z],color=colorset[v],lw=2.5,label='v1.'+v[-1])
                if not k:a.plot(t,[float(r['active_N']) for r in z],color=colorset[v],lw=1.4,ls='--')
            a.set(xlim=(0,100),xticks=range(0,101,10),ylabel=('力（N）','踝矩（N·m）')[k])
            if k:a.set_xlabel('同侧步态周期（%）')
            else:a.set_title(('右侧','左侧')[j]);a.legend(loc='upper left')
    save(f,'05_gait','上图实线为交互力，虚线为实际主动分量。下图为装置在人体踝轴产生的力矩，负值对应跖屈。两版共用同一条运动轨迹。')
    f,ax=chart('06   /   R4','右脚摆动末段，能撤掉的力与剩余张力是两个量','沿用 A0 右侧 74 个周期。左图比较全程最高请求与零指令的力差，右图在 80% 加载，87.5% 处分为保持与撤令两支。',1,2,w=14,h=7)
    a=ax[0,0];cs=csvrows('controllability')
    for j,v in enumerate(('11','14')):
        z=[r for r in cs if r['path']=='A0' and r['side']=='R' and r['version']==v and int(r['lo_pct'])>=70]
        y=[float(i['under_fraction'])*100 for i in z];a.bar(np.arange(len(y))+.36*j,y,width=.35,color=colorset[v],label='v1.'+v[-1])
        for k,val in enumerate(y):a.text(k+.36*j,val+1.5,f'{val:.1f}',ha='center',color=colorset[v],size=9)
        with np.load(E/('late-'+v+'-A0.npz')) as dump:z=dump['data']
        tx=np.linspace(.80,.993,152);cuts=np.flatnonzero(np.diff(z[:,1],prepend=2)<0)
        z=np.stack([[np.interp(tx,part[:,1],part[:,n]) for n in (3,4)] for part in np.split(z,cuts[1:])])
        mean=np.mean(z,axis=0)
        for n,l in enumerate(['保持至 95%','87.5% 撤令']):
            ax[0,1].plot(tx*100,mean[n],ls=['--','-'][n],lw=2.1,color=colorset[v],label='v1.'+v[-1]+'  '+l)
    a.set(title='调节余量小于 1 N 的采样占比',xticks=np.arange(6)+.18,xticklabels=['70–75','75–80','80–85','85–90','90–95','95–100'],ylim=(0,113),ylabel='占比（%）',xlabel='同侧步态周期（%）')
    a.legend(loc='upper left')
    a=ax[0,1];a.axvline(87.5,color=gray,lw=1);a.set(title='右踝末段的直接撤令试验',xlabel='同侧步态周期（%）',ylabel='平均交互力（N）',ylim=(-4,178),xlim=(80,100))
    a.legend(loc='upper right',ncol=2,fontsize=9)
    save(f,'06_late_release','右图为额外时窗试验，不代替 30% 至 55% 的验收。v1.4 在步态 95% 的交互力中位数约 25.24 N，已回落到被动基线。')
def walking():
    r=read(E/'closed.json');g=r['groups']
    labels=['01  旧版无设备','02  新版无设备','03  新版仅质量','04  旧版零指令','05  新版零指令','06  旧版恒定','07  新版恒定','08  新版步相']
    f,ax=chart('07   /   R5','冻结同一个人体策略，比较八种条件','每组使用相同 24 个移动起点。严格走稳还要满足速度、侧移、交替触地和所有硬约束。所有跌倒均保留。',1,2,w=14,h=7.9)
    f.subplots_adjust(left=.17,wspace=.19,top=.735,bottom=.13)
    for j,pair in enumerate([('completed','strict'),('fall','human')]):
        a=ax[0,j];a.set(ylim=(7.7,-.75),xlim=(0,26),xticks=range(0,25,4),yticks=np.arange(8),yticklabels=labels if not j else ['']*8,xlabel='回合数（每组 24）')
        for k,t in enumerate(pair):
            color=[['#8FABBF',teal],[red,'#C58427']][j][k]
            y=[q[t] for q in g];yy=np.arange(8)+.32*k-.16
            a.barh(yy,y,color=color,height=.285,label=dict(completed='走满 90 秒',strict='严格通过',fall='跌倒',human='人体硬违规')[t])
            for val,x in zip(y,yy):a.text(val+.3,x,str(val),va='center',color=navy,fontsize=10)
        a.legend(ncol=2,bbox_to_anchor=(0.,1.105),loc='upper left')
    save(f,'07_walking','跌倒与人体硬违规可以出现在同一回合。仅质量组不施力，零指令组允许存在被动张力。')
    f,ax=chart('08   /   R5','走稳回合与七人开发参考的差距','每个回合取误差较大的一侧，再取严格走稳回合的中位数。颜色和数字表示误差与原容差之比。1 为容差边界。',w=13,h=8)
    f.subplots_adjust(left=.23,right=.95,top=.715,bottom=.13)
    a=ax[0,0];a.grid(False);z=np.array([[q[k] if q[k] is not None else np.nan for k in LABELS] for q in g])/np.array(r['thresholds'])
    cm=colors.LinearSegmentedColormap.from_list('err',['#8DD3C6','#EFF5F6','#F2BB7D','#B44126'])
    a.imshow(z,aspect='auto',cmap=cm,norm=colors.TwoSlopeNorm(vcenter=1,vmin=0,vmax=6))
    a.set(xticks=range(7),xticklabels=['髋角','膝角','踝角','垂直地面反力','步频','归一化步长','支撑占比'],yticks=range(8),yticklabels=[x+f"   n={q['strict']}" for x,q in zip(labels,g)])
    for (i,j),v in np.ndenumerate(z):a.text(j,i,'NA' if not np.isfinite(v) else f'{v:.2f}',color=navy if not np.isfinite(v) or v<4.6 else 'white',va='center',ha='center')
    a.xaxis.tick_top()
    save(f,'08_gait_errors','暖色表示超出容差。七项指标用于描述当前人体，还不能证明外骨骼带来减负，也不参与本轮工程放行。')
if __name__=='__main__':
    for k in sys.argv[1:]:dict(chain=chain,statics=statics,dynamic=dynamic,walking=walking)[k]()
