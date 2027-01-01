"""Review of tonic and phase-dependent muscle effects on training states and independent reports from the original evaluator."""
from host_gate import require_worker
require_worker()
from visual_stage import *
import saturation_review as reports
from saturation_review import short
def cut():
    rows=sorted([read(p) for p in Path('servers').glob('*/output/registry/*.json')],key=lambda t:t['time'])
    arms={h:[x for x in rows if x['host']==h and x['change'].startswith('tone_')] for h in 'AB'}
    if len(arms['A'])<6 or len(arms['B'])<2:return [],0
    end=max(arms['A'][5]['time'],arms['B'][1]['time'])
    return [r for r in rows if r['time']<=end],end
def pair(h):
    stage,label={'A':('R1_recovery','R1  膝关节屈曲与直行'),'B':('R2_gait','R2  足底载荷与前进速度')}[h]
    rows,end=cut()
    options=[r for r in rows if r['host']==h and r['change'].startswith('tone_') and r['score']['ratio']]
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
    return Path(stage,'round12'),ps,label
def video(h):
    reports.pair=pair;reports.video(h)

def diagnostic(name):
    p=Path('logs','tonus-'+name)
    v=read(p.with_suffix('.json'))
    assert v['split']=='train' and v['actor']==sha(model(name[6],name)/'latest.npz') and v['platform']=='Mac'
    assert sha(p.with_suffix('.npz'))==v['archive'] and v['source']==sha('src/tonus.py')
    assert len(v['indices'])==4 and set(v['indices'])<=set(read('queue/stride.json')['normal'])
    with np.load(p.with_suffix('.npz')) as f:
        y=f['measures'].mean(1)
        ok=np.flatnonzero(np.isfinite(y).all(1))
        assert 0 in ok and len(y)==77 and all(x['split']=='train' for x in v['rows'])
        return dict(count=len(ok),total=len(y),index=ok,scores=y[ok],base=y[0],substeps=v['substeps'])
def profiles(root,h):
    n='cycle-A-00116' if h=='A' else 'cycle-B-00041'
    v=diagnostic(n);t=v['scores'];x=t[:,2];idx=v['index']
    f,axes=start('减轻触地冲击时，前进速度也可能下降',
       f"Mac    ·    {short(n)}    ·    4 个普通训练起点均有效的试验 {len(t)}/77    ·    只改变双侧人体输出层偏置    ·    含原策略",1,2,7.15)
    for ax,j,ylabel in zip(axes,[0,1],['垂直力 RMSE（体重倍数）','膝角 RMSE（°）']):
        ax.axvspan(.81,.99,color=green,alpha=.09)
        ax.set_title(['落地冲击与速度','屈膝与速度'][j],loc='left')
        for ok,tone,lab in [(idx==0,amber,'原策略'),((idx>0)&(idx<=52),blue,'单肌变化'),(idx>=53,green,'多肌变化')]:
            ax.scatter(x[ok],t[ok,j],s=80 if lab=='原策略' else 29,alpha=1 if lab=='原策略' else .70,marker='D' if lab=='原策略' else 'o',c=tone,label=lab,zorder=5 if lab=='原策略' else 3)
        ax.set_xlabel('平均速度（m/s）');ax.set_ylabel(ylabel)
        ax.grid(axis='y',alpha=.14);ax.legend(ncol=3,loc='upper center',frameon=False,fontsize=10);ax.margins(y=.22)
    save(f,root,'15_tonus','每点为四次短时试验的均值。浅绿色区域标出验收速度区间。短时走速和误差不计入开发集成绩，未完成的样本保存在诊断记录中。')
def joint(root):
    data=[];tags=[]
    for name in ['cycle-A-00116','cycle-B-00041']:
        v=diagnostic(name)
        s=v['scores']
        good=s[(s[:,2]>=.81)&(s[:,2]<=.99)&(s[:,4]==0)]
        assert len(good)
        data.append([v['base'],s[np.argmin(s[:,0])],good[np.argmin(good[:,0])]])
        tags.append(short(name)+'   '+str(len(good))+'/'+str(len(s)))
    f,axes=start('将速度与交替触地纳入短时筛查后，重新比较垂直力误差',
         'Mac    ·    4 个普通训练起点均有效    ·    横轴分母为有效试验数，分子为平均速度在 0.81–0.99 m/s 且无重复触地的试验数',1,2,7.22)
    for j,ax in enumerate(axes):
        k=[0,2][j];y=np.asarray(data)[:,:,k]
        ax.set_title(['垂直地面反力误差','平均前进速度'][j],loc='left')
        for col,label,color in [(0,'原策略',grey),(1,'最低力误差',blue),(2,'筛查后最低力误差',green)]:
            x=np.arange(len(tags))+(col-1)*.245
            ax.bar(x,y[:,col],width=.215,color=color,label=label)
            for u,v in zip(x,y[:,col]):ax.annotate(f'{v:.3f}',(u,v),xytext=(0,5),textcoords='offset points',ha='center',color=color,fontsize=10)
        ax.set_xticks(range(len(tags)),tags)
        ax.set_ylabel(['RMSE（体重倍数）','速度（m/s）'][j])
        ax.set_ylim(0,np.max(y)*1.3);ax.legend(ncol=3,loc='upper center',frameon=False,fontsize=9.6);ax.grid(axis='y',alpha=.1)
    save(f,root,'16_velocity','各组使用同一套短时结果，保留未配对记录。筛查使用四例平均速度，不能据此判断单个起点是否走稳。最终开发评估仍用原始 90 秒判据。')
def charts(h):
    root,ps,label=pair(h)
    panels(root,[(short(p.name),2,p/'full') for p in ps],label)
    profiles(root,h);joint(root)
if __name__=='__main__':
    if sys.argv[1:]==['check']:
        root=Path('logs/preview-tone');profiles(root,'A');joint(root)
    else:
        for h in 'AB':
            if sys.argv[1:]==['video']:video(h)
            elif sys.argv[1:]==['charts']:charts(h)
            else:raise SystemExit(2)
