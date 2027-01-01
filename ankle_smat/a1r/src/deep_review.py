"""Check a four-contact experiment and the same architecture operating on unseen training starts."""
from host_gate import require_worker
require_worker()
from visual_stage import *
import saturation_review as reports
from saturation_review import short
def cut():
    rows=sorted([read(p) for p in Path('servers').glob('*/output/registry/*.json')],key=lambda t:t['time'])
    arms={h:[x for x in rows if x['host']==h and x['change'].startswith('deep_')] for h in 'AB'}
    if len(arms['A'])<6 or len(arms['B'])<2:return [],0
    end=max(arms['A'][5]['time'],arms['B'][1]['time'])
    return [r for r in rows if r['time']<=end],end
def pair(h):
    stage,label={'A':('R1_recovery','R1  短时换重与连续直行'),'B':('R2_gait','R2  三层人体网络的步态调节')}[h]
    rows,end=cut()
    options=[r for r in rows if r['host']==h and r['change'].startswith('deep_') and r['score']['ratio']]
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
    return Path(stage,'round16'),ps,label
def video(h):
    reports.pair=pair;reports.video(h)



CASES=['cycle-A-00136','cycle-B-00043']
def roots(tag):
    return [Path('logs',key+'-'+tag+'-'+str(j)) for key,j in [('sequence',0),('seqevent',0),('deep',CASES.index(tag))]]
def diagnostics(tag):
    origin,actual,learned=roots(tag)
    a,b,c=[read(folder/'summary.json') for folder in (origin,actual,learned)]
    assert a['split']==b['split']==c['split']=='train' and not any(d['ppo'] for d in [a,b,c])
    assert a['source']==sha('src/sequence_probe.py')==b['pre'] and b['comparison']==sha(origin/'summary.json')
    assert b['source']==sha('src/sequence_event.py') and c['source']==sha('src/deep_basis.py')
    assert a['profile']==b['profile'] and a['profile']['source']==b['parent']==c['snapshot']==sha(model(tag[6],tag)/'latest.npz')
    assert len(a['updates'])==54 and len(b['search']['history'])==80 and len(c['steps'])==42
    assert b['checks'][1]['trajectory']==b['checks'][2]['trajectory']
    for folder,name,report in [(origin,'replay',a['replay'][1]['report']),(actual,'release',b['checks'][1]),(actual,'repeat',b['checks'][2])]:
        assert sha(folder/(name+'.npz'))==report['archive']
    assert not set(c['train'])&set(c['check']) and len(c['check'])==10 and len(c['pairs'])==2
    state=[]
    for item in c['results']:
        rows=item['records'];eligible=[r for r in rows if r['ok']]
        assert len(eligible)==item['ok'] and [r['i'] for r in rows]==c['check'] and all(r['split']=='train' for r in rows)
        ok=[r for r in eligible if .81<=r['speed']<=.99 and abs(r['drift'])<=.36 and r['repeated']==0]
        a0=np.mean([[r['speed'],r['err'][1],r['err'][3]] for r in eligible],0) if eligible else None
        state.append(dict(index=item['index'],eligible=len(eligible),pass_count=len(ok),mean=a0))
    wave=[a['before']['mean'],a['replay'][1]['early']['mean'],b['search']['after']['check']['mean']]
    return dict(parent=short(tag),physical=a['physical']+b['physical']+c['physical'],measured=wave,complete=b['usable'],release=b['checks'][1],
                network=state,initial=c['steps'][0]['previous'],last=c['steps'][-1]['loss'],length=a['replay'][1]['report']['size'])
def prefix(root,items):
    f,axes=start('以实际落脚时刻训练，短期承重误差下降，膝角误差增大','Mac 普通训练起点    ·    各取四次连续换重，左右各一周期    ·    只在原触地事件计算误差，不平移波形    ·    以下为单次诊断',1,2,7.25)
    for ax,j,title,unit in zip(axes,[1,0],['垂直地面反力','膝屈曲角'],['左右平均 RMSE（体重倍数）','左右平均 RMSE（°）']):
        ax.set_title(title,loc='left');idx=np.arange(2)
        for k,(color,label) in enumerate([(grey,'原策略'),(blue,'固定节拍'),(green,'实际触地')]):
            bars=ax.bar(idx+(k-1)*.258,[r['measured'][k][j] for r in items],width=.235,color=color,label=label)
            ax.bar_label(bars,fmt='%.3f' if j else '%.2f',padding=3,fontsize=10)
        ax.set_ylim(0,ax.get_ylim()[1]*1.21);ax.set_ylabel(unit);ax.legend(frameon=False,ncol=3,loc='upper center',fontsize=10)
        ax.set_xticks(idx,[r['parent']+f"  ·  {r['length']/50:.2f} 秒" for r in items]);ax.grid(axis='y',alpha=.14)
    save(f,root,'15_event','固定节拍和实际触地两项均有短时肌肉引导，迭代数不同。B43 撤去引导后越界，已保留失败。两个短窗均未用于监督训练或开发验收。')
def retention(root,items):
    f,axes=start('从完整起点自主行走，检查能否同时保持速度与方向','Mac    ·    原人体网络的三层权重同时参与调整    ·    每个模型另用 10 个普通训练起点，各跑 13 秒或至失败    ·    标注为短筛合格例数',1,2,7.3)
    for ax,r in zip(axes,items):
        ax.set_title(r['parent']+'    训练起点短走',loc='left')
        rows=[d for d in r['network'] if d['eligible']]
        u=np.asarray([x['mean'] for x in rows])
        ax.axvspan(.81,.99,color=green,alpha=.095)
        ax.plot(u[:,0],u[:,2],lw=1,color=grey,alpha=.48)
        ax.scatter(u[:,0],u[:,2],s=70,c=[grey if x['index']==0 else blue for x in rows],zorder=3)
        assert all(d['pass_count']==0 for d in r['network'][1:])
        ax.annotate('原策略  '+str(rows[0]['pass_count'])+'/10',(u[0,0],u[0,2]),xytext=(10,6),textcoords='offset points',ha='left',color=grey)
        ax.text(.065,.27,'新网络均为 0/10',transform=ax.transAxes,fontsize=12,color=blue)
        ax.axhline(P['tol'][3],ls='--',color=red,lw=1.1)
        ax.set_xlim(min(.58,min(u[:,0])-.04),max(1.02,max(u[:,0])+.05));ax.set_ylim(.04,max(.385,max(u[:,2])+.055))
        ax.set_xlabel('有效回合平均速度（米/秒）');ax.set_ylabel('有效回合平均垂直力误差（体重倍数）')
        ax.grid(axis='y',alpha=.12)
    save(f,root,'16_transfer','灰点为父策略，蓝点为新网络，浅绿带为速度区间，虚线为力误差上限。没有有效回合的模型无均值，报告另列。此处只诊断，正式评价使用完整回合的跨回合中位数。')
def charts(h):
    root,ps,label=pair(h)
    panels(root,[(short(p.name),2,p/'full') for p in ps],label)
    items=[diagnostics(t) for t in CASES];prefix(root,items);retention(root,items)
if __name__=='__main__':
    if sys.argv[1:]==['check']:
        root=Path('logs/preview-deep');items=[diagnostics(t) for t in CASES];prefix(root,items);retention(root,items)
    else:
        for h in 'AB':
            if sys.argv[1:]==['video']:video(h)
            elif sys.argv[1:]==['charts']:charts(h)
            else:raise SystemExit(2)
