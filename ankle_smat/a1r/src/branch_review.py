"""Review of secondary training proposals on training states and independent reports from the original evaluator."""
from host_gate import require_worker
require_worker()
from visual_stage import *
import saturation_review as reports
from saturation_review import short
def cut():
    rows=sorted([read(p) for p in Path('servers').glob('*/output/registry/*.json')],key=lambda t:t['time'])
    arms={h:[x for x in rows if x['host']==h and x['change'].startswith('anchor_')] for h in 'AB'}
    if len(arms['A'])<6 or len(arms['B'])<2:return [],0
    end=max(arms['A'][5]['time'],arms['B'][1]['time'])
    return [r for r in rows if r['time']<=end],end
def pair(h):
    stage,label={'A':('R1_recovery','R1  备选参数与直行保持'),'B':('R2_gait','R2  支撑与负荷转移')}[h]
    rows,end=cut()
    options=[r for r in rows if r['host']==h and r['change'].startswith('anchor_') and r['score']['ratio']]
    def key(r):
        s=r['score'];quality=max(s['ratio'])+.35*s['ratio'][1]+.1*sum(s['ratio'])
        return (s['hard'],-s['strict'],quality) if h=='A' else (quality+.21*s['hard']+.17*(24-s['strict']),s['hard'],-s['strict'])
    sel=min(options,key=key)
    name=sel['candidate'];child=model(h,name)
    line=read(child/'trained.json')['lineage']
    parents=[r['candidate'] for r in rows if r['trained']['snapshot']==line]
    assert len(parents)==1
    ps=[]
    for tag in [parents[0],name]:
        p=model(tag[6],tag);ps.append(p)
        v=read(f'logs/{tag[6]}-candidates-{tag}-sync.json')
        assert v['verified'] and v['files']['latest.npz']==sha(p/'latest.npz') and v['files']['latest.pt']==sha(p/'latest.pt')
    assert read(ps[1]/'config.json')['parent']==sha(ps[0]/'latest.pt')
    return Path(stage,'round11'),ps,label
def video(h):
    reports.pair=pair;reports.video(h)
def diagnostic(name):
    f=Path('logs','origin-'+name+'.json')
    v=read(f)
    assert v['platform']=='Mac' and v['split']=='train' and v['archive']==sha(f.with_suffix('.npz'))
    assert v['stage']==sha(model(name[6],name)/'search/summary.json')
    return v
def profiles(root,h):
    from landing import desired
    n='cycle-A-00108' if h=='A' else 'cycle-B-00041'
    src=diagnostic(n)
    tag=short(n);i=src['proposal']['index'];stats=src['stats']
    u,v=stats[0]['events'],stats[1]['events']
    f,axes=start('从训练内备选参数出发，落地屈膝有改善，承重仍过快',
       f"Mac    ·    {tag} 的训练内第 {i} 号备选参数    ·    成对普通训练起点 {len(src['paired'])}/8    ·    双侧完整周期 {u} 和 {v} 个    ·    7 人开发参考",1,2,6.95)
    target=desired()['curves'].mean(0)
    for ax,j,title,unit in zip(axes,[1,3],['支撑腿屈曲','同侧垂直地面反力'],['膝屈曲角（°）','力 / 体重']):
        ax.axvspan(0,24,color=amber,alpha=.1)
        ax.set_title(title,loc='left')
        ax.plot(target[j],ls='--',lw=2,color=grey,label='真人参考')
        for row,color,label in zip(stats,[blue,green],['父策略','训练内备选']):
            ax.plot(row['average'][j],color=color,lw=2.1,label=label)
        ax.set_xlabel('同侧触地至下次触地（%）');ax.set_ylabel(unit)
        ax.set_xlim(0,100);ax.grid(axis='y',alpha=.14);ax.legend(ncol=3,fontsize=10,loc='upper center',frameon=False);ax.margins(y=.21)
    save(f,root,'15_alternative','曲线按原始触地事件归一周期，仅展示训练库平均波形。青色曲线来自输出层变化后的试验，未经过本轮 PPO 和正式开发判分，不代表验收结果。')
def retention(root):
    f,axes=start('候选收缩到父策略附近时，部分步态改善也随之丢失','原搜索的训练内筛查    ·    每组 10 个普通训练起点    ·    仅比较两种参数都能完成且有有效步态周期的配对，未计入开发成绩',1,2,7.05)
    data=[];names=[]
    for n in ['cycle-A-00108','cycle-A-00114','cycle-B-00041']:
        src=diagnostic(n);r=read(model(n[6],n)/'search/summary.json')
        rows=[r['validation'][i]['all'][:10] for i in [0,src['proposal']['index'],r['selected']]]
        assert all(v['split']=='train' for d in rows for v in d)
        good=[i for i in range(10) if all(d[i]['ok'] for d in rows)]
        assert all(len(set(d[i]['i'] for d in rows))==1 for i in range(10)) and good
        data.append([[np.mean([d[i]['err'][j] for i in good]) for d in rows] for j in (1,3)])
        names.append(short(n)+f"   {len(good)}/10")
    for j,ax in enumerate(axes):
        ax.set_title(['膝角误差','垂直力误差'][j],loc='left')
        for m,label,color in [(0,'父策略',blue),(1,'备选参数',green),(2,'原选中参数',grey)]:
            x=np.arange(len(names))+(m-1)*.248
            y=np.asarray(data)[:,j,m]
            ax.bar(x,y,width=.222,color=color,label=label)
            for u,v in zip(x,y):ax.annotate(f'{v:.2f}',(u,v),xytext=(0,5),textcoords='offset points',ha='center',color=color,fontsize=10)
        ax.set_xticks(range(len(names)),names)
        ax.set_ylabel(['RMSE（°）','RMSE（体重倍数）'][j])
        ax.set_ylim(0,np.max(np.asarray(data)[:,j])*1.28);ax.legend(ncol=3,loc='upper center',frameon=False);ax.grid(axis='y',alpha=.1)
    save(f,root,'16_selection','每根柱为配对训练起点较差侧误差的均值。保留全部未配对记录。原筛查同时考虑起步和违规，单项均值较好不保证通过。')
def charts(h):
    root,ps,label=pair(h)
    panels(root,[(short(p.name),2,p/'full') for p in ps],label)
    profiles(root,h);retention(root)
if __name__=='__main__':
    if sys.argv[1:]==['check']:
        root=Path('logs/preview-anchor');profiles(root,'A');retention(root)
    else:
        for h in 'AB':
            if sys.argv[1:]==['video']:video(h)
            elif sys.argv[1:]==['charts']:charts(h)
            else:raise SystemExit(2)
