"""Review of signed perturbations on training states and independent reports from the original evaluator."""
from host_gate import require_worker
require_worker()
from visual_stage import *
import saturation_review as reports
from saturation_review import short
def cut():
    rows=sorted([read(p) for p in Path('servers').glob('*/output/registry/*.json')],key=lambda t:t['time'])
    arms={h:[x for x in rows if x['host']==h and x['change'].startswith('pulses_')] for h in 'AB'}
    if len(arms['A'])<5 or len(arms['B'])<2:return [],0
    end=max(arms['A'][4]['time'],arms['B'][1]['time'])
    return [r for r in rows if r['time']<=end],end
def pair(h):
    stage,label={'A':('R1_recovery','R1  着地屈膝与恢复'),'B':('R2_gait','R2  后脚推蹬与承重')}[h]
    rows,end=cut()
    options=[r for r in rows if r['host']==h and r['change'].startswith('pulses_') and r['score']['ratio']]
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
    return Path(stage,'round09'),ps,label
def video(h):
    reports.pair=pair;reports.video(h)
def baseline(n):
    name='cycle-A-'+str(n).zfill(5)
    f=Path('logs','strike-'+name+'.npz');summary=read(f.with_suffix('.json'))
    assert summary['archive']==sha(f) and summary['split']=='train' and summary['unusable']==0
    assert summary['policy']==sha(model('A',name)/'latest.npz')
    with np.load(f) as z:y=z['result']
    assert y.shape==(6,265,11) and np.isfinite(y).all()
    return y,summary
def effects(root,h):
    if h=='A':
        title='落脚时多屈膝，支撑中段仍接近伸直'
        indices=[2,3,4]
        names=['触地时','触地后 80–240 ms','触地后 240–400 ms']
        label='屈膝角度（°）'
        foot='每点对应一个普通训练起点。粗线为六次事件均值。角度为原始坐标换算，负值表示超过伸直位。此处只比较时窗，正式验收使用原全周期误差。'
    else:
        title='后脚多承担一部分重量，前脚的冲击也随之变化'
        indices=[5,6,10]
        names=['前脚 0–80 ms 均值','后脚 0–80 ms 均值','前脚局部峰值']
        label='单脚垂直力 / 体重'
        foot='每点对应一个普通训练起点。粗线为六次事件均值。峰值窗口从触地前 20 ms 到触地后 100 ms，图中原始采样仅用于诊断。'
    f,axes=start(title,'Mac 无设备人体回放    ·    每份策略取 6 个训练起点的自然触地各一次    ·    50 Hz 记录    ·    未施加脉冲的对照组',1,2,6.75)
    for ax,n,col in zip(axes,(79,85),(blue,green)):
        y,s=baseline(n);v=y[:,0,indices]
        ax.set_title('A'+str(n)+'     '+s['policy'][:8],loc='left',color=col)
        for j,values in enumerate(v.T):
            ax.scatter(j+np.linspace(-.17,.17,len(values)),values,s=32,alpha=.52,color=col)
            ax.plot([j-.24,j+.24],[np.mean(values)]*2,lw=3,color=col)
            ax.text(j,max(values)+(.23 if h=='A' else .065),f'{np.mean(values):.2f}',color=ink,ha='center')
        ax.set_xticks(range(3),names,fontsize=10);ax.set_ylabel(label)
        ax.set_xlim(-.48,2.48);ax.set_ylim(*((-2.,12.6) if h=='A' else (0,2.2)))
        ax.grid(axis='y',alpha=.16);ax.axhline(0,color=grey,lw=.85)
    save(f,root,'15_impact',foot)
def sensitivity(root,h):
    f,axes=start('短时肌肉兴奋变化的作用取决于时机','每个柱为 6 个训练起点相对无脉冲回放的平均差    ·    +0.17 为截断前兴奋增量峰值    ·    时间相对原策略触地帧',1,2,6.8)
    target=2 if h=='A' else 5
    muscle=2 if h=='A' else 11
    ticks=[-9,-5,-1,4,10,16]
    for ax,n in zip(axes,(79,85)):
        y,s=baseline(n)
        for c,name,col in [(0,'落地侧',blue),(1,'对侧',green)]:
            ids=[1+s['probes'].index([p,c,muscle]) for p in ticks]
            diff=y[:,ids,target]-y[:,0:1,target];u=np.arange(len(ids))+(c-.5)*.36
            v=diff.mean(0)
            ax.bar(u,v,width=.34,color=col,label=name)
            ax.vlines(u,diff.min(0),diff.max(0),color=col,lw=1.25,alpha=.85)
        ax.grid(axis='y',alpha=.14)
        ax.axhline(0,color=grey,lw=.9)
        ax.set_title('A'+str(n)+'    '+('腘绳肌' if h=='A' else '比目鱼肌'),loc='left')
        ax.set_xticks(np.arange(len(ticks)),[str(i*20) for i in ticks])
        ax.set_xlabel('短脉冲峰值相对触地时刻（ms）')
        ax.set_ylabel('触地膝角变化（°）' if h=='A' else '前脚最初 80 ms 垂直力变化（体重倍数）')
        ax.margins(y=.28);ax.legend(ncol=2,frameon=False,loc='upper right')
    save(f,root,'16_responses','竖线给出六个起点的最小至最大变化。保留原始肌肉兴奋上下界。仅在训练库复制完整状态做敏感性试验，学生独立评估时不会加脉冲。')
def charts(h):
    root,ps,label=pair(h)
    panels(root,[(short(p.name),2,p/'full') for p in ps],label)
    effects(root,h);sensitivity(root,h)
if __name__=='__main__':
    for h in 'AB':
        if sys.argv[1:]==['video']:video(h)
        elif sys.argv[1:]==['charts']:charts(h)
        elif sys.argv[1:]==['check']:
            root=Path('logs/preview-pulse-'+h);effects(root,h);sensitivity(root,h)
        else:raise SystemExit(2)
