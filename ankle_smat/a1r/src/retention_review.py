"""Review training-only displacement and report the frozen development results separately."""
from host_gate import require_worker
require_worker()
from visual_stage import *
import saturation_review as reports
from saturation_review import short
def cut():
    rows=sorted([read(p) for p in Path('servers').glob('*/output/registry/*.json')],key=lambda t:t['time'])
    arms={h:[x for x in rows if x['host']==h and x['change'].startswith('retention_')] for h in 'AB'}
    if len(arms['A'])<6 or len(arms['B'])<2:return [],0
    end=max(arms['A'][5]['time'],arms['B'][1]['time'])
    return [r for r in rows if r['time']<=end],end
def pair(h):
    stage,label={'A':('R1_recovery','R1  恢复动作保持'),'B':('R2_gait','R2  训练更新与步态变化')}[h]
    rows,end=cut()
    options=[r for r in rows if r['host']==h and r['change'].startswith('retention_') and r['score']['ratio']]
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
    return Path(stage,'round19'),ps,label
def video(h):
    reports.pair=pair;reports.video(h)



CASES=[f'cycle-A-{i:05}' for i in (169,170,173,176,177,178,179,180,181)]+[f'cycle-B-{i:05}' for i in (59,60,61,62)]
def roots(tag):return [Path('logs','drift-study',tag)]
def diagnostics(tag):
    root=roots(tag)[0];r=read(root/'summary.json')
    assert r['platform']=='Mac' and r['tag']==tag and r['split']=='train' and not r['ppo']
    assert r['source']==sha('src/policy_drift.py') and r['input']==sha('src/moment_probe.py')
    assert r['wave']==sha(root/'errors.npz') and r['records']==sha(root/'profile.json')
    q=model(tag[6],tag);p=model(tag[6],r['parent'])
    assert r['policy']==[sha(p/'latest.npz'),sha(q/'pre_ppo.npz'),sha(q/'latest.npz')]
    assert sha(q/'search/summary.json')==r['held'] and read(q/'search/summary.json')['checked']==r['ids']
    assert len(set(r['ids']))==18 and set(r['ids'])<=set(read('queue/stride.json')['legal'])
    rows=read(root/'profile.json')
    assert len(rows)==18*len(r['unique']) and all(t['split']=='train' and t['i']==r['ids'][i%18] for i,t in enumerate(rows))
    assert r['physical']==sum(t['nsub'] for t in rows)
    from tangent_fit import profile
    data=[]
    for stage,code in enumerate(r['policy']):
        i=r['unique'].index(code)*18
        g=[(v,None) for v in rows[i:i+18]]
        for k,b in [('normal',g[:10]),('difficult',g[10:])]:
            m=profile(b)
            for name in ['n','hard','valid','safe']:assert m[name]==r['statistics'][stage][k][name]
        data.append([r['statistics'][stage][k]['safe'] for k in ('normal','difficult')]+[sum(r['statistics'][stage][k]['hard'] for k in ('normal','difficult'))])
    return dict(tag=short(tag),counts=data,physical=r['physical'],rms=r['magnitude'][1],matched=len(r['matched']))
def figures(root,items):
    n=len(items);indices=np.arange(n)
    scores=np.array([v['counts'] for v in items])
    f,axes=start('同一批训练起点在更新前后能否平稳行走','Mac    ·    每种策略独立运行 22.2 秒或至终止    ·    蓝色为 PPO 前，绿色为更新后    ·    训练短筛只作诊断',1,2,7.35)
    for k,ax in enumerate(axes):
        m=10 if k==0 else 8
        ax.set_title(('普通' if k==0 else '困难')+f"训练起点    {scores[:,1,k].sum()} → {scores[:,2,k].sum()}  /  {n*m}",loc='left')
        for j,color in enumerate([blue,green]):
            ax.bar(indices+.34*(j-.5),scores[:,j+1,k],width=.326,color=color)
        ax.set_xticks(indices,[v['tag'] for v in items],rotation=55,fontsize=9)
        ax.set_ylabel(f'短筛达标数（每次 {m} 例）');ax.set_ylim(0,m+.6);ax.grid(axis='y',alpha=.13)
    save(f,root,'15_training','每对都从相同的训练状态出发。训练起点会在不同候选间重复。短筛检查速度、侧移、连续行走、踝角和交替接触，开发验收另用完整 90 秒。')
    f,axes=start('PPO 改动了多少人体动作','Mac    ·    在同一组训练观测上对比 26 路原始网络输出    ·    横轴为策略编号，灰线为中位数    ·    右图统计全部 18 个起点',1,2,7.35)
    a,b=axes
    value=np.array([v['rms'] for v in items])
    a.set_title('相同观测上的输出变化',loc='left');a.bar(indices,value,color=blue,width=.67)
    a.axhline(np.median(value),ls='--',lw=1.35,color=grey);a.set_ylabel('输出差的均方根（无量纲）')
    b.set_title('训练回合出现踝角越界的次数',loc='left')
    for j,color in enumerate([blue,green]):
        b.bar(indices+.34*(j-.5),scores[:,j+1,2],width=.326,color=color,label=['PPO 前','PPO 后'][j])
    b.set_ylabel('越界回合（每次 18 例）');b.set_ylim(0,max(4,scores[:,:,2].max()+1))
    b.legend(loc='upper right',frameon=False,ncol=2)
    for ax in axes:
        ax.set_xticks(indices,[v['tag'] for v in items],rotation=55,fontsize=9);ax.grid(axis='y',alpha=.13)
    save(f,root,'16_drift','左图按 PPO 前的连续轨迹每五帧采样一次，包括未走完的轨迹。右图按各自的仿真回放统计。此处没有用开发起点训练或调整策略。')
def charts(h):
    root,ps,label=pair(h)
    panels(root,[(short(p.name),2,p/'full') for p in ps],label)
    figures(root,[diagnostics(t) for t in CASES])
if __name__=='__main__':
    if sys.argv[1:]==['check']:
        root=Path('logs/preview-retention');figures(root,[diagnostics(t) for t in CASES])
    else:
        for h in 'AB':
            if sys.argv[1:]==['video']:video(h)
            elif sys.argv[1:]==['charts']:charts(h)
            else:raise SystemExit(2)
