"""Stage charts derive from complete frozen records. No curves enter ranking."""
from host_gate import require_worker
require_worker()
from basis import *
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager,colors
from gait import lowpass
import csv
for f in ('/System/Library/Fonts/Hiragino Sans GB.ttc','/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'):
    if Path(f).exists():
        font_manager.fontManager.addfont(f)
        plt.rcParams['font.family']=font_manager.FontProperties(fname=f).get_name()
        break
ink='#163248';blue='#205D9D';green='#007C70';red='#BD472C';grey='#577185';amber='#F3B451'
plt.rcParams.update({'font.size':11,'axes.unicode_minus':False,'text.color':ink,'axes.labelcolor':grey,'axes.edgecolor':'#BACBD4','xtick.color':grey,'ytick.color':grey,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'savefig.facecolor':'white'})
def start(title,sub,rows=1,cols=1,height=6.7):
    f,a=plt.subplots(rows,cols,figsize=(14,height),squeeze=False)
    f.subplots_adjust(left=.085,right=.965,top=1-1.33/height,bottom=.86/height,wspace=.23,hspace=.41)
    f.text(.045,1-.49/height,title,fontsize=20,color=ink)
    f.text(.045,1-.86/height,sub,fontsize=11,color=grey)
    return f,a.ravel()
def save(f,root,name,foot):
    dest=root/'figures';dest.mkdir(parents=True,exist_ok=True)
    f.text(.045,.26/f.get_figheight(),foot,color=grey,size=10)
    for ext in ['png','pdf']:f.savefig(dest/(name+'.'+ext),dpi=185)
    plt.close(f)
def readtrack(p,c,i):
    return read(p/f'{c}-{i:02}.json')
def panels(root,items,label):
    names=[k[0] for k in items];pal=[blue,'#9C6B1F',green,red,'#7554AA','#137F92']
    rows=[[readtrack(p,c,i) for i in range(24)] for name,c,p in items]
    hdr='A1-R   /   v1.4    ·    '+label+'    ·    '+ '    /    '.join(f"{nm} {rs[0]['policy'][:7]}" for nm,rs in zip(names,rows))
    scores=[read(p/'scores'/f'{c}.json') for _,c,p in items]
    f,(a,b)=start('同一起点在不同条件下的行走结果',hdr,2,1,8.1)
    for ax,metric in [(a,'strict'),(b,'hard')]:
        data=np.array([[2 if r['strict'] else 1 if r['complete'] else 0 for r in rs] if metric=='strict' else [int(r['hard']) for r in rs] for rs in rows])
        cm=[red,amber,green] if metric=='strict' else ['#DBE9EC',red]
        ax.imshow(data,aspect='auto',cmap=colors.ListedColormap(cm),vmin=0,vmax=len(cm)-1)
        for i,g in enumerate(data):
            for j,m in enumerate(g):ax.text(j,i,('跌','满','过')[m] if metric=='strict' else ('·','越')[m],ha='center',va='center',color='white' if (m!=1 if metric=='strict' else m==1) else ink)
        ax.set_yticks(range(len(rows)),[f'{n}  {s[metric]}/24' for n,s in zip(names,scores)],fontsize=10)
        ax.set_xticks(range(24),[f'{k:02}' for k in range(24)])
        ax.set_title('严格走稳     过 = 全部走稳条件达标，满 = 走满但未达标，跌 = 跌倒' if metric=='strict' else '硬违规回合     每个物理步核对双侧踝角和装置约束',loc='left',fontsize=12)
    b.set_xlabel('开发起点编号')
    save(f,root,'01_starts','所有跌倒回合均保留。每组同一份确定性人体权重，单次移动起步，最长 90 秒。')
    f,(a,)=start('七项真人步态误差离验收线有多远',hdr)
    width=.78/len(rows);x=np.arange(7)
    for j,(s,n) in enumerate(zip(scores,names)):
        if s['ratio'] is None:continue
        y=np.array(s['ratio']);pos=x+(j-(len(rows)-1)*.5)*width
        bars=a.bar(pos,y,width*.87,label=f"{n}   n={s['counts'][0]}/24",color=pal[j])
        if len(rows)<=4:a.bar_label(bars,fmt='%.2f',fontsize=9,padding=3)
    a.axhline(1,color=red,linestyle='--',lw=1.3,label='通过上限 = 1')
    a.set_xticks(x,['髋角','膝角','踝角','垂直地面反力','步频','归一化步长','支撑相比例']);a.set_ylabel('误差 / 原始容差（倍）')
    a.set_ylim(0,max(1.5,a.get_ylim()[1]*1.14));a.legend(ncol=2,frameon=False,loc='upper left')
    save(f,root,'02_tolerances','每个严格通过的回合取左右误差较大侧，再跨回合取中位数。七人开发参考与训练目标共用。')
    curves=[];landings=[];forces=[];early=[]
    for (name,c,p),rs in zip(items,rows):
        gr=[];ev=[];mg=[];u=[];er=[]
        for r in rs:
            with np.load(p/f"{c}-{r['index']:02}.npz") as z:
                phys=z['physics'];margin=(.349-phys[:6000,:,1].max(axis=1))*180/np.pi;er.append(margin)
                if c==5:mg.append([r['side'][j]['peak_N'] for j in 'RL'])
                if not r['strict']:continue
                g=from_sim(z,r['mass_kg']);gr.append(g['curves'])
                qp=z['qpos'];force=z['vgrf_N'];clock=z['time'];hits=z['hit']
                for j,k in enumerate((11,28)):
                    for t in np.flatnonzero(hits[:,j] & (clock>=10)):
                        if t+10>=len(clock):continue
                        u.append(np.array([np.degrees(-qp[t-5:t+11,k]),force[t-5:t+11,j]/(r['mass_kg']*9.81)]))
        curves.append(np.mean(gr,axis=(0,1)) if gr else None);landings.append(np.mean(u,axis=0) if u else None)
        forces.append(mg);early.append(er)
    with np.load('reference/dev_reference.npz') as z:ref=z['steady_subjects_curves'].mean(axis=1)
    f,axes=start('稳态步态与七人开发参考',hdr,2,2,9)
    for k,(a,title) in enumerate(zip(axes,['髋屈曲角（度）','膝屈曲角（度）','踝背屈角（度）','全足垂直地面反力（倍体重）'])):
        mean=ref[:,k].mean(0);std=ref[:,k].std(0);x=np.arange(101)
        a.fill_between(x,mean-std,mean+std,color='#D9E5EC')
        a.plot(x,mean,color=ink,lw=1.6,ls='--',label='七人均值 ± 1 SD')
        for j,g in enumerate(curves):
            if g is not None:a.plot(x,g[k],color=pal[j],label=names[j]+' '+str(scores[j]['strict'])+'/24',lw=1.9)
        a.set_ylabel(title);a.set_xlabel('同侧步态周期（%）');a.set_xlim(0,100)
        if k==0:a.legend(fontsize=9,ncol=2,frameon=False)
    save(f,root,'03_gait','展示时平均左右侧，仅用走稳者的 10–90 秒完整周期。严格判分使用较差侧，原始容差不变。')
    f,axes=start('落脚附近的膝屈曲与全足受力',hdr,1,2,6.7)
    for k,a in enumerate(axes):
        for j,p in enumerate(landings):
            if p is not None:a.plot(np.arange(-100,201,20),p[k],lw=2,color=pal[j],label=names[j]+f"  n={scores[j]['strict']}/24")
        a.axvline(0,ls='--',lw=1,color=grey);a.set_xlabel('相对确认触地时刻（毫秒）');a.set_ylabel(['膝屈曲角（度）','全足垂直力（倍体重）'][k]);a.legend(frameon=False)
    save(f,root,'04_landing','按原始力 20 N、连续两帧去抖判定触地。仅用于诊断，未移动相位或改变判分。')
    f,axes=start('起步前五秒内的踝背屈限位余量',hdr,len(rows),1,2.4*len(rows)+2)
    for j,a in enumerate(axes):
        for i,margin in enumerate(early[j]):
            a.plot((np.arange(len(margin))+1)/1200,margin,color=red if rows[j][i]['hard'] else pal[j],lw=1.1 if rows[j][i]['hard'] else .6,alpha=.94 if rows[j][i]['hard'] else .34)
        a.axhline(0,color=ink,ls='--',lw=1);a.set_xlim(0,5);a.set_ylabel(names[j]+'（度）');a.set_title(f"前五秒跌倒 {len(scores[j]['early'])}/24    硬违规 {scores[j]['hard']}/24",loc='left',fontsize=11)
    axes[-1].set_xlabel('起步后时间（秒）')
    save(f,root,'05_recovery','每条线对应一个起点。取两侧较小余量，低于零表示超过背屈限位。红色为发生硬违规的完整回合。')
    if any(forces):
        f,(a,)=start('零指令下的单侧交互力峰值',hdr)
        count=sum(bool(x) for x in forces)
        for j,q in enumerate(forces):
            if q:
                for k,n in enumerate('右左'):
                    a.plot(np.arange(24),np.array(q)[:,k],marker='o',lw=1.7,label=names[j]+' '+n+'侧',color=[blue,green][k],ls='-' if count==1 or j==0 else '--')
        a.axhline(0,color=red,lw=1.4,ls='--',label='主动和请求均为 0 N')
        a.set(ylabel='总交互力峰值（N）',xlabel='开发起点编号',xticks=np.arange(24));a.legend(ncol=3,frameon=False)
        save(f,root,'06_passive','每侧包含全部 24 回合，含跌倒。零主动驱动仍保留 v1.4 的被动张力、阻尼和回弹。')
if __name__=='__main__':
    root=Path('R0_baseline')
    panels(root,[(n,c,root/'trajectories') for n,c in zip(['无设备','仅质量','完整被动'],C)],'第 56 段')
