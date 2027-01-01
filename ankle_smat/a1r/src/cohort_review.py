"""Review of fixed panels and independent muscle changes on training states and independent reports from the original evaluator."""
from host_gate import require_worker
require_worker()
from visual_stage import *
import saturation_review as reports
from saturation_review import short
def cut():
    rows=sorted([read(p) for p in Path('servers').glob('*/output/registry/*.json')],key=lambda t:t['time'])
    arms={h:[x for x in rows if x['host']==h and x['change'].startswith('consistent_')] for h in 'AB'}
    if len(arms['A'])<6 or len(arms['B'])<2:return [],0
    end=max(arms['A'][5]['time'],arms['B'][1]['time'])
    return [r for r in rows if r['time']<=end],end
def pair(h):
    stage,label={'A':('R1_recovery','R1  多起点恢复与直行'),'B':('R2_gait','R2  逐肌调节与步态保持')}[h]
    rows,end=cut()
    options=[r for r in rows if r['host']==h and r['change'].startswith('consistent_') and r['score']['ratio']]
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
    return Path(stage,'round14'),ps,label
def video(h):
    reports.pair=pair;reports.video(h)



TRIALS=['cycle-A-00120-13-32','cycle-A-00117-13-29','cycle-B-00044-9-20','cycle-A-00084-29-21','cycle-B-00034-38-13','cycle-B-00036-44-19']
def diagnostic(tag):
    f=Path('logs','headroom-'+tag)
    d=read(f.with_suffix('.json'))
    assert d['source'] in [sha('src/unseen_probe.py'),sha('logs/unseen-initial.py')]
    assert d['archive']==sha(f.with_suffix('.npz')) and d['split']=='train' and d['platform']=='Mac'
    assert len(d['used'])==10 and len(set(d['used']))==10
    assert not set(d['used'])&set(q['i'] for q in d['original'])
    assert all(r['split']=='train' for r in d['rows']+d['original'])
    def stats(g):
        ok=[r for r in g if r['ok']];speed=sum(.81<=r['speed']<=.99 and abs(r['drift'])<.45 and not r['repeated'] for r in ok)
        return dict(count=len(g),valid=len(ok),speed=int(speed),mean=np.mean([[r['err'][1],r['err'][3],r['speed']] for r in ok],0))
    return dict(original=stats(d['original']),repeat=stats(d['rows'][10:]),id=short(d['candidate']),physical=d['physical'])
def pilot(tag):
    d=read('logs/panel-'+tag+'/pilot.json')
    assert d['platform']=='Mac' and d['split']=='train' and d['ppo'] is False and len(d['test'])==10 and not set(d['test'])&set(d['panel'])
    assert d['source']==sha('src/field_preview.py') and d['spec']['field']==sha('src/feedback_field.py')
    assert len(d['steps'])==6 and all(v['winner']<=v['first'] for v in d['steps'])
    return d
def profiles(root,h):
    data=[diagnostic(tag) for tag in TRIALS]
    f,axes=start('只看少数起点，容易高估肌肉调整的效果',
       '原搜索    ·    双机各 3 个训练方案    ·    初筛每组 2 或 3 例    ·    Mac 换用 10 个互不重复的普通训练起点，各走 14.4 秒',1,2,7.2)
    for ax,j,text in zip(axes,[0,1],['膝角 RMSE（°）','垂直力 RMSE（体重倍数）']):
        ax.set_title(['膝关节','地面反力'][j],loc='left')
        idx=np.arange(len(data))
        for k,color,key,label in [(-1,grey,'original','原短筛'),(1,blue,'repeat','换起点短走')]:
            ax.bar(idx+k*.178,[d[key]['mean'][j] for d in data],width=.33,color=color,label=label)
        ax.set_xticks(idx,[d['id']+'\n'+str(d['repeat']['valid'])+'/10' for d in data])
        ax.set_ylabel(text)
        ax.set_ylim(0,ax.get_ylim()[1]*1.21)
        ax.grid(axis='y',alpha=.12);ax.legend(ncol=2,loc='upper center',frameon=False,fontsize=10)
    save(f,root,'15_screen','分子为在新起点有效完成短走的例数。仅对有效结果求均值。平台、时长和样本均有变化，不能据此单独归因或替代 90 秒验收。')
def joint(root):
    tests=[pilot(n) for n in ['cycle-A-00121','cycle-B-00043']]
    f,axes=start('同一组训练起点上连续比较六次，随后换十个起点复查',
         'Mac    ·    诊断用短走    ·    拟合每组 3 例，复查每组 10 例    ·    只用原 67 维观测    ·    不含新采样 PPO 和开发评估',1,2,7.1)
    ax=axes[0]
    for t,c in zip(tests,[blue,green]):
        curve=[t['steps'][0]['first']]+[r['winner'] for r in t['steps']]
        ax.plot(range(7),curve,marker='o',color=c,lw=2,label=short(t['case']))
    ax.set_title('固定起点上的搜索目标',loc='left');ax.set_xlabel('更新次数');ax.set_ylabel('训练代价（越小越好）')
    ax.legend(frameon=False);ax.grid(axis='y',alpha=.14)
    ax=axes[1]
    for j,c,lab in [(0,grey,'原策略'),(1,blue,'六次比较后')]:
        x=np.arange(2)+(j-.5)*.37
        y=[t['result'][j]['safe'] for t in tests]
        ax.bar(x,y,width=.34,label=lab,color=c)
        for u,v in zip(x,y):ax.annotate(str(v),(u,v),ha='center',xytext=(0,5),textcoords='offset points',color=c)
    ax.set_title('新起点短走筛查',loc='left')
    ax.set_ylabel('满足短筛条件的例数（共 10 例）');ax.set_xticks(range(2),[short(t['case']) for t in tests])
    ax.set_ylim(0,12.5);ax.set_yticks(range(0,11,2));ax.legend(frameon=False,ncol=2,loc='upper center');ax.grid(axis='y',alpha=.13)
    save(f,root,'16_cohort','短筛用训练期速度、侧移与交替规则。搜索代价降低只能说明当前三例改进，不能保证新起点走稳。所有失败均已保留。')
def charts(h):
    root,ps,label=pair(h)
    panels(root,[(short(p.name),2,p/'full') for p in ps],label)
    profiles(root,h);joint(root)
if __name__=='__main__':
    if sys.argv[1:]==['check']:
        root=Path('logs/preview-cohort');profiles(root,'A');joint(root)
    else:
        for h in 'AB':
            if sys.argv[1:]==['video']:video(h)
            elif sys.argv[1:]==['charts']:charts(h)
            else:raise SystemExit(2)
