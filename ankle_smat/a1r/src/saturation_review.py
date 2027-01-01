"""Seventh milestone. All development panels use the original scores. Loading analysis uses the training split."""
from host_gate import require_worker
require_worker()
from visual_stage import *
def short(n):return n[6]+str(int(n[8:]))
def pair(h):
    name={'A':'cycle-A-00079','B':'cycle-B-00027'}[h]
    stage,label={'A':('R1_recovery','R1  起步与支撑腿交接'),'B':('R2_gait','R2  肌肉指令与落地冲击')}[h]
    child=model(h,name)
    line=read(child/'trained.json')['lineage']
    parents=[x['candidate'] for p in Path('servers').glob('*/output/registry/*.json') if (x:=read(p))['trained']['snapshot']==line]
    assert len(parents)==1
    ps=[]
    for tag in [parents[0],name]:
        path=model(tag[6],tag);ps.append(path)
        t=read(f'logs/{tag[6]}-candidates-{tag}-sync.json')
        assert t['verified'] and t['files']['latest.npz']==sha(path/'latest.npz') and t['files']['latest.pt']==sha(path/'latest.pt')
    assert read(ps[1]/'config.json')['parent']==sha(ps[0]/'latest.pt')
    return Path(stage,'round07'),ps,label
def video(h):
    root,ps,tag=pair(h)
    p,q=[f/'full' for f in ps];i=pick([(2,p),(2,q)])
    dst=root/'videos';file=dst/'comparison.mp4'
    if (dst/'manifest.json').exists():
        a=read(dst/'manifest.json')['videos'][0];assert sha(file)==a['sha256'] and a['frames']==a['decoded'];return
    scenes=[segment(p,2,i,short(ps[0].name)+' 父策略  ·  自主行走',11,5),segment(q,2,i,short(ps[1].name)+' 学生  ·  自主行走',11,5)]
    faults=[r for k in range(24) if (r:=readtrack(q,2,k))['fall']]
    if faults:
        row=min(faults,key=lambda t:t['elapsed_s'])
        j=row['index'];lo=max(0,row['elapsed_s']-1.95)
        scenes.extend([segment(p,2,j,'父策略  ·  同起点慢放',lo,2,4),segment(q,2,j,'学生策略  ·  失败慢放',lo,2,4)])
    record=film(file,scenes,tag)
    if faults:record['selection']+=' Earliest student fall and same window under the frozen parent. Full episode retained.'
    put(file.with_suffix('.json'),record);put(dst/'manifest.json',dict(videos=[record]))
def diagnosis(root,h):
    sources=['cycle-A-00049','cycle-B-00019'];col=[blue,green]
    sets=[read('logs/transfer-'+tag+'.json') for tag in sources]
    assert all(r['split']=='train' and r['platform']=='Mac' and r['complete']==5 and r['policy']==sha(model(tag[6],tag)/'latest.npz') and r['archive']==sha('logs/transfer-'+tag+'.npz') for r,tag in zip(sets,sources))
    ref=target()['curves'].mean(0)
    sub='无设备   /   Mac 训练库诊断    ·    每个模型相同的 5 个普通起点    ·    '+'    /    '.join(f'{short(n)} {t["cycles"]} 个完整周期' for n,t in zip(sources,sets))+'    ·    左右合并'
    c=np.arange(101)
    if h=='A':
        f,(a,b)=start('落地时膝盖接近伸直，股直肌指令接近上限',sub,1,2,7.05)
        a.plot(c,ref[1],lw=2.35,ls='--',label='7 人参考',color=ink)
        for s,t,color in zip(sources,sets,col):
            a.plot(c,t['mean'][1],color=color,label=short(s),lw=2.2)
            b.plot(c,t['mean'][7+8],color=color,lw=2.2,label=short(s)+' 股直肌')
            b.plot(c,t['mean'][7+9],color=color,lw=1.9,ls=':',label=short(s)+' 股广肌')
        a.set_ylabel('膝关节屈曲（°）');a.set_title('屈膝不足主要出现在支撑期',loc='left')
        b.set_ylabel('兴奋指令（0 至 1）');b.set_ylim(-.05,1.09)
        b.set_title('双侧伸膝肌群的指令',loc='left')
        for ax in (a,b):ax.axvspan(0,40,color='#DAE7EE',alpha=.45);ax.legend(loc='center left',frameon=True,fontsize=10)
        foot='背景色标出前 40% 步态周期。角度使用原版 6 Hz 滤波，肌肉指令是当时策略的直接输出映射。诊断只用于确定训练方向。'
    else:
        f,(a,b)=start('垂直力偏差集中在着地附近，后脚卸力过早',sub,1,2,7.05)
        a.plot(c,ref[3],color=ink,ls='--',lw=2.25,label='7 人参考')
        count=np.arange(7)
        for i,(s,t,color) in enumerate(zip(sources,sets,col)):
            a.plot(c,t['mean'][3],color=color,label=short(s),lw=2.2)
            bars=b.bar(count+(i-.5)*.365,np.asarray(t['shares'])[:,3]*100,color=color,width=.35,label=short(s))
            b.bar_label(bars,fmt='%.0f',fontsize=9,padding=3)
        a.set_title('全足垂直地面反力',loc='left');a.set_ylabel('力 / 体重（BW）')
        a.axvspan(41,62,color='#DAE7EE',alpha=.5);a.set_ylim(-.15,1.75)
        b.set_title('各相位占总平方误差的比例',loc='left')
        b.set_ylabel('平方误差占比（%）');b.set_ylim(0,40)
        b.set_xticks(count,['0–5','6–17','18–39','40–53','54–66','67–92','93–100'],fontsize=9,rotation=15)
        for ax in (a,b):ax.legend(frameon=False)
        foot='使用 15 Hz 滤波。首尾均保留同侧触地时点。右图先合并双侧周期再计算 101 点误差占比。正式判分使用原版较差侧规则。'
    for ax in (a,b):
        ax.grid(axis='y',color='#DFE6EC',lw=.7);ax.set_axisbelow(True);ax.set_xlabel('同侧触地后的周期位置（%）')
        if ax==a or h=='A':ax.set_xlim(0,100)
    save(f,root,'15_loading',foot)
def charts(h):
    root,ps,tag=pair(h)
    panels(root,[(short(p.name),2,p/'full') for p in ps],tag)
    diagnosis(root,h)
if __name__=='__main__':
    for h in 'AB':
        if sys.argv[1:]==['video']:video(h)
        elif sys.argv[1:]==['charts']:charts(h)
        elif sys.argv[1:]==['diagnostic']:diagnosis(Path('R1_recovery' if h=='A' else 'R2_gait','round07'),h)
        else:raise SystemExit(2)
