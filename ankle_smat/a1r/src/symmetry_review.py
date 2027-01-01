"""Compare verified parent/child rollouts on the first zero-overrun policy and cadence branch."""
from host_gate import require_worker
require_worker()
from visual_stage import *
def pair(h):
    if h=='A':names=[30,37];stage='R1_recovery';label='R1  双侧踝角与起步稳定'
    elif h=='B':names=[7,14];stage='R2_gait';label='R2  步频与地面反力'
    else:raise ValueError(h)
    ps=[]
    for idx in names:
        name=f'cycle-{h}-{idx:05}';p=model(h,name);ps.append(p)
        r=read(f'logs/{h}-candidates-{name}-sync.json')
        assert r['verified'] and r['files']['latest.npz']==sha(p/'latest.npz')
    assert read(ps[-1]/'trained.json')['lineage']==sha(ps[0]/'latest.pt')
    return Path(stage,'round05'),ps,label
def video(h):
    root,ps,tag=pair(h);p,q=[f/'full' for f in ps];i=pick([(2,p),(2,q)])
    dst=root/'videos';file=dst/'comparison.mp4'
    if (dst/'manifest.json').exists():assert sha(file)==read(dst/'manifest.json')['videos'][0]['sha256'];return
    scenes=[segment(p,2,i,'父策略  ·  自主行走',11,5),segment(q,2,i,'学生策略  ·  自主行走',11,5)]
    faults=[readtrack(q,2,k) for k in range(24) if readtrack(q,2,k)['fall']]
    if faults:
        j=min(faults,key=lambda t:t['elapsed_s'])['index']
        scenes.extend([segment(p,2,j,'父策略  ·  同起点慢放',0,2,4),segment(q,2,j,'学生策略  ·  失败慢放',0,2,4)])
    result=film(file,scenes,tag)
    result['selection']+=' Untrimmed earliest student fall and same start under the frozen parent.'
    put(file.with_suffix('.json'),result);put(dst/'manifest.json',dict(videos=[result]))
def charts(h):
    root,ps,tag=pair(h)
    panels(root,[('父策略',2,ps[0]/'full'),('学生',2,ps[1]/'full')],tag)
    if h=='A':
        f,(a,b)=start('首次零硬违规仍有 3 个起点跌倒','左图仅统计训练期接近踝角上限的真实标签    ·    右图为同一起点 08 的完整开发回放    ·    所有轨迹均为人体自主行走',1,2,6.9)
        n=[33,34,35,37];x=np.arange(len(n))
        rows=[read(model('A',f'cycle-A-{i:05}')/'search/fit.json') for i in n]
        for side,k,color in [(0,'右踝',blue),(1,'左踝',green)]:
            bar=a.bar(x+(side-.5)*.34,[q['coverage'][side]['rare'] for q in rows],.32,color=color,label=k)
            a.bar_label(bar,padding=4,fontsize=10)
        a.set_xticks(x,[f'A{i}' for i in n]);a.set_ylim(0,24);a.set_ylabel('接近上限的真实训练帧数');a.legend(frameon=False,ncol=2)
        a.set_title('训练库覆盖    ·    各 48 个合法起点',loc='left')
        b.axhline(np.degrees(.349),color=red,ls='--',label='关节上限')
        for folder,col in zip(ps,[blue,green]):
            rec=readtrack(folder/'full',2,8)
            with np.load(folder/'full/2-08.npz') as z:
                q=np.degrees(z['physics'][:,1,1]);x=(np.arange(len(q))+1)/1200.
                b.plot(x,q,color=col,label=f"{rec['policy'][:8]}  ·  {x[-1]:.3f} 秒跌倒")
                b.scatter(x[-1],q[-1],c=col,s=32)
        b.set_title('开发起点 08    ·    左踝背屈角',loc='left')
        b.set_xlabel('起步后时间（秒）');b.set_ylabel('左踝角度（度）');b.legend(fontsize=9,frameon=False,loc='lower left')
        save(f,root,'14_sides','双侧回归给 A37 增加了 9 个左侧镜像标签，仅作为训练约束。图示没有把镜像计入真实训练样本，没有更改任何仿真初态。')
    else:
        f,(a,b)=start('步频误差降低，落地受力差距仍大','B07 为本轮首个候选 B14 的父策略    ·    每份策略各 24 个开发起点    ·    步态只统计严格走稳的回合    ·    七名开发参考用于训练和评价',1,2,7.)
        n=[7,14,15,16]
        results=[read(model('B',f'cycle-B-{i:05}')/'full/scores/2.json') for i in n]
        for ax,j,title in [(a,4,'步频误差（步/分）'),(b,3,'全足垂直力误差（BW）')]:
            val=[r['median'][j] for r in results];tol=results[0]['tol'][j]
            bars=ax.bar(range(len(n)),val,color=[green if y<=tol else blue for y in val],width=.62)
            ax.axhline(tol,c=red,ls='--',label='通过上限 %.4f'%tol,zorder=0)
            ax.bar_label(bars,labels=[f'{y:.3f}' for y in val],padding=5,fontsize=10)
            ax.set_title(title,loc='left');ax.set_ylim(0,max(val)*1.28);ax.legend(frameon=False,loc='upper left')
            ax.set_xticks(range(len(n)),[f"B{i:02}\n{r['strict']}/24" for i,r in zip(n,results)])
        save(f,root,'14_tempo','柱下标出对应的严格通过数。B15 搜索阶段没有保留临时参数，随后从原父权重执行 PPO。其他指标和硬违规见同一策略的完整报告。')
if __name__=='__main__':
    for h in 'AB':
        if sys.argv[1:]==['video']:video(h)
        elif sys.argv[1:]==['charts']:charts(h)
        else:raise SystemExit(2)
