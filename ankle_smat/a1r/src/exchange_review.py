"""Review of two-foot load exchange on training states and independent reports from the original evaluator."""
from host_gate import require_worker
require_worker()
from visual_stage import *
import saturation_review as reports
from saturation_review import short
def cut():
    rows=sorted([read(p) for p in Path('servers').glob('*/output/registry/*.json')],key=lambda t:t['time'])
    arms={h:[x for x in rows if x['host']==h and x['change'].startswith('exchange_')] for h in 'AB'}
    if len(arms['A'])<6 or len(arms['B'])<2:return [],0
    end=max(arms['A'][5]['time'],arms['B'][1]['time'])
    return [r for r in rows if r['time']<=end],end
def pair(h):
    stage,label={'A':('R1_recovery','R1  触地前屈膝与平衡'),'B':('R2_gait','R2  双脚之间的负荷转移')}[h]
    rows,end=cut()
    options=[r for r in rows if r['host']==h and r['change'].startswith('exchange_') and r['score']['ratio']]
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
    return Path(stage,'round13'),ps,label
def video(h):
    reports.pair=pair;reports.video(h)


def diagnostic(name):
    p=Path('logs','exchange-'+name)
    v=read(p.with_suffix('.json'))
    assert v['split']=='train' and v['actor']==sha(model(name[6],name)/'latest.npz') and v['platform']=='Mac'
    assert v['evidence_only'] and sha(p.with_suffix('.npz'))==v['archive'] and v['source']==sha('src/paired_loading.py')
    r=next(z for z in read('queue/paired-loading.json') if z['name']==name)
    assert v['archive']==r['sha'] and v['optimization']==6 and set(v['ids'])<=set(read('queue/stride.json')['normal'])
    a=Path('logs','projected-'+name)
    u=read(a.with_suffix('.json'))
    assert u['split']=='train' and u['policy']==v['actor'] and u['archive']==sha(a.with_suffix('.npz')) and u['source']==sha('src/exchange_basis.py')
    assert set(u['test']).isdisjoint(u['fit']+v['ids']) and len(u['test'])==4
    with np.load(p.with_suffix('.npz')) as z:
        i=r['selection']
        b=z['measures'][[0,i],6:]
        assert np.isfinite(b).all() and len(b[0])>0
    rows=np.array([[d['speed'],d['err'][3],d['err'][1],abs(d['drift'])] if d['ok'] else np.full(4,np.nan) for d in u['rows']]).reshape(40,4,4)
    complete=np.isfinite(rows).all((1,2))
    return dict(n=b.shape[1],tag=short(name),index=i,stats=b.mean(1),trials=rows[complete].mean(1),physical=v['physical']+u['physical'],speed=np.mean(b[:,:,2],axis=1))
def profiles(root,h):
    n='cycle-A-00121' if h=='A' else 'cycle-B-00043'
    v=diagnostic(n);a=v['stats']
    f,axes=start('同时调整前脚承重和后脚推蹬，短时接触误差减小',
       f"Mac    ·    {short(n)}    ·    训练起点窗口，拟合 6 个，另取 {v['n']} 个参与筛选    ·    每段 41 个控制帧    ·    非自主行走验收",1,2,7.1)
    for ax,j,text in zip(axes,[8,26],['前脚垂直地面反力','后脚垂直地面反力']):
        ax.set_title(text,loc='left')
        ax.axhline(0,color=grey,alpha=.9,ls='--',lw=1.55,label='参考零误差')
        for z,tone,label in zip(a,[blue,green],['原策略','短时扰动']):
            ax.plot(np.arange(18)*20,z[j:j+18],color=tone,lw=2.1,label=label)
        ax.set_xlabel('前脚触地事件后的时间（ms）')
        ax.set_ylabel('模拟值减参考值（体重倍数）');ax.set_xlim(0,340)
        ax.grid(axis='y',alpha=.14);ax.legend(ncol=3,loc='upper center',frameon=False,fontsize=10);ax.margins(y=.25)
    save(f,root,'15_exchange','仅作局部诊断。后脚目标以参考步态的半周期位置估计。锚点取原触地事件，无移相择优，不改变任何开发指标。')
def joint(root):
    data=[diagnostic(n) for n in ['cycle-A-00121','cycle-B-00043']]
    f,axes=start('把双侧变化映射到人体网络后，重新检验连续行走',
         'Mac    ·    另取 10 个普通训练起点拟合，4 个作短时对照    ·    每点表示 4 个起点均有有效周期的一种输出层变化，含原策略',1,2,7.25)
    for v,ax in zip(data,axes):
        a=v['trials']
        ax.set_title(f"{v['tag']}    ·    四例均有效 {len(a)}/40",loc='left')
        ax.axvspan(.81,.99,color=green,alpha=.085)
        ax.scatter(a[1:,0],a[1:,1],c=blue,s=47,alpha=.77,label='输出层试验')
        ax.scatter(a[0,0],a[0,1],c=amber,s=66,marker='D',label='原策略')
        ax.set_xlabel('速度（m/s）');ax.set_ylabel('垂直力 RMSE（体重倍数）')
        ax.legend(frameon=False,ncol=2,loc='upper center');ax.grid(axis='y',alpha=.13);ax.margins(y=.23)
    save(f,root,'16_projection','浅绿色为开发验收的走速范围。所有短窗和短时试验只用于确定搜索方向，保留全部失败，开发判分仍使用单一冻结人体。')
def charts(h):
    root,ps,label=pair(h)
    panels(root,[(short(p.name),2,p/'full') for p in ps],label)
    profiles(root,h);joint(root)
if __name__=='__main__':
    if sys.argv[1:]==['check']:
        root=Path('logs/preview-exchange');profiles(root,'A');joint(root)
    else:
        for h in 'AB':
            if sys.argv[1:]==['video']:video(h)
            elif sys.argv[1:]==['charts']:charts(h)
            else:raise SystemExit(2)
