"""Review of sustained activation on training states and independent reports from the original evaluator."""
from host_gate import require_worker
require_worker()
from visual_stage import *
import saturation_review as reports
from saturation_review import short
def cut():
    rows=sorted([read(p) for p in Path('servers').glob('*/output/registry/*.json')],key=lambda t:t['time'])
    arms={h:[x for x in rows if x['host']==h and x['change'].startswith('stance_')] for h in 'AB'}
    if len(arms['A'])<7 or len(arms['B'])<2:return [],0
    end=max(arms['A'][6]['time'],arms['B'][1]['time'])
    return [r for r in rows if r['time']<=end],end
def pair(h):
    stage,label={'A':('R1_recovery','R1  支撑期屈膝与稳定性'),'B':('R2_gait','R2  侧移与稳定行走')}[h]
    rows,end=cut()
    options=[r for r in rows if r['host']==h and r['change'].startswith('stance_') and r['score']['ratio']]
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
    return Path(stage,'round10'),ps,label
def video(h):
    reports.pair=pair;reports.video(h)
def windows(n):
    name='cycle-A-'+str(n).zfill(5)
    p=Path('logs','hold-'+name+'.npz');info=read(p.with_suffix('.json'))
    assert sha(p)==info['archive'] and info['model']==sha(model('A',name)/'latest.npz')
    assert info['split']=='train' and len(info['used'])==6
    with np.load(p) as z:
        labels=z['specs'].tolist()
        stretch=[1.,2,-3,19] if n==79 else [1.,0,-3,19]
        positions=[labels.index(v) for v in [[0.,0,0,0],stretch]]
        y=z['trial'][:,positions]
    assert np.isfinite(y).all()
    return y,info
def flexion(root):
    f,axes=start('同一次落脚，延长肌肉兴奋能否保持屈膝','Mac 普通训练起点    ·    每份模型取 6 次自然触地    ·    同一完整状态分支    ·    只读比较短时训练试验',1,2,7.)
    for ax,n,method in zip(axes,[79,85],['后侧大腿和髋肌组合','腘绳肌']):
        y,q=windows(n)
        ax.set_title('A'+str(n)+'    '+method,loc='left')
        for j,color,name in [(0,blue,'父策略'),(1,green,'持续兴奋试验')]:
            values=y[:,j,2:5];x=np.arange(3)+.11*(2*j-1)
            ax.plot(x,values.T,color=color,alpha=.18,lw=1)
            ax.plot(x,values.mean(0),'-o',color=color,lw=2,label=name)
        ax.set_xticks(range(3),['触地时','80–240 ms','240–400 ms'])
        ax.set_ylabel('膝屈曲（°）');ax.grid(axis='y',alpha=.14);ax.margins(y=.26);ax.legend(ncol=2,frameon=False,loc='upper right')
    save(f,root,'15_held','粗线为平均值，细线为单次事件。短时对照按原轨迹的触地时刻施加兴奋，不能用于独立推理。两个面板的干预不同，不能直接比较干预强度。')
def repeated(root):
    f,axes=start('单次触地有改善，双腿连续施加仍会失稳','Mac 普通训练起点    ·    每份模型 4 个起点    ·    按已发生的触地估相    ·    记录至 259 帧或首次失败',1,2,7.1)
    for ax,n in zip(axes,[79,85]):
        r=read('logs/steady-cycle-A-'+str(n).zfill(5)+'.json')
        assert r['split']=='train' and len(r['ids'])==4
        assert r['conditions'][2]==[0,1.,-3,19,1] and r['conditions'][6]==[2,.94,-3,19,1]
        for a,c,label,delta in [(0,blue,'原策略',-.22),(2,green,'腘绳肌',0.),(6,red,'后侧大腿和髋肌',.22)]:
            y=r['rows'][4*a:4*a+4]
            heights=[g['steps']/50 for g in y]
            ax.bar(np.arange(4)+delta,heights,width=.195,color=c,label=label)
            for k,item in enumerate(y):
                text='到时' if item['ok'] else '跌倒' if item['fall'] else '越界' if item['gap']< -1.e-8 else '不足'
                ax.text(k+delta,heights[k]+.12,text,ha='center',fontsize=8,color=c)
        ax.set_title('A'+str(n)+'    '+r['model'][:8],loc='left')
        ax.set_xticks(range(4),[str(t) for t in r['ids']]);ax.set_xlabel('普通训练起点编号')
        ax.set_ylabel('已执行控制帧折算时间（s）');ax.set_ylim(0.,6.42);ax.grid(axis='y',alpha=.1);ax.legend(ncol=3,fontsize=10,frameon=False,loc='upper center')
    save(f,root,'16_continuous','到时表示完成约 5.18 秒的短时诊断。提前终止按最后一个控制帧计，精确子步另存。这些片段不作教师示范和开发验收成绩。')
def charts(h):
    root,ps,label=pair(h)
    panels(root,[(short(p.name),2,p/'full') for p in ps],label)
    flexion(root);repeated(root)
if __name__=='__main__':
    if sys.argv[1:]==['check']:
        root=Path('logs/preview-stance');flexion(root);repeated(root)
    else:
        for h in 'AB':
            if sys.argv[1:]==['video']:video(h)
            elif sys.argv[1:]==['charts']:charts(h)
            else:raise SystemExit(2)
